# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 7: previsão fora da amostra (treino 2015–2022, teste 2023–2025)
"""Etapa 7 — A matriz prevê bem o que não viu?

Executada por ``run_all.py`` depois das Etapas 1–6, para Serra e para o
município escolhido (Vitória).

Treino: transições válidas com as duas semanas em 2015–2022 (SE de chegada
<= 202252; a transição 202252 → 202301 fica fora, decisão A35). P̂_treino por
máxima verossimilhança (α = 0, A19) e π_treino = π(P̂_treino).

Teste: para cada semana t de 2023–2025 com nível e cada h ∈ {1, 4, 8} cuja
semana t + h (no calendário epidemiológico) existe e tem nível, três
previsões (Eqs. E7.1–E7.3):

* cadeia: p = e_{X_t} P̂_treino^h (C: ``mk_matpow``; numpy: h produtos
  vetor-linha × matriz);
* persistência: p = e_{X_t};
* climatologia: p = π_treino.

Pontuações (Eqs. E7.4–E7.5): Brier multicategoria
BS = (1/T) Σ_t ||p_t − e_{X_{t+h}}||²₂ e logarítmica
LS = −(1/T) Σ_t ln max(p_t(X_{t+h}), 10⁻⁶) — por semana e, como segundo
caminho, pela matriz de contagens defasadas N^(h) do teste (Eq. E7.6).
Diferenças cadeia − referência com IC por bootstrap de blocos circulares
(A37). Pontuações também por ano da semana-alvo (2024: epidemia).

Saídas: ``results/tabelas/e7_P_treino.csv``, ``e7_pontuacoes.csv``,
``e7_pontuacoes_por_ano.csv``, ``e7_diferencas.csv``, ``e7_previsoes.csv``,
``e7_resumo.csv``, ``verificacao_e7.csv``; figura
``results/figuras/e7_previsao_2024.{pdf,png}``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # execução como script: python src/etapa7.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import etapa2 as e2  # noqa: E402
from src import etapa3 as e3  # noqa: E402
from src import etapa4 as e4  # noqa: E402
from src import markov as ref  # noqa: E402
from src.graficos import ESTILO, formatador_virgula, plt, salvar_figura  # noqa: E402

MUNICIPIOS = {"serra": comum.GEOCODE_SERRA, "vitoria": comum.GEOCODE_ESCOLHIDO}
NOMES = e2.NOMES
N_ESTADOS = len(comum.NIVEIS)
SE_FIM_TREINO = 202252
SE_INICIO_TESTE = 202301
HORIZONTES = (1, 4, 8)
METODOS = ("cadeia", "persistencia", "climatologia")
REFERENCIAS = ("persistencia", "climatologia")
PISO = 1e-6                    # piso da pontuação logarítmica (enunciado)
ANO_FIGURA, H_FIGURA = 2024, 4
N_BOOT = 2000                  # réplicas do bootstrap de blocos (A37)
BLOCO = 13                     # semanas por bloco (A37)
TOL_PREVISAO = 1e-12           # soma 1; cadeia C × numpy
TOL_PONTUACAO = 1e-12          # por semana × por N^(h); persistência × forma fechada
TOL_PI = e3.TOL_METODOS        # π_treino C × numpy; resíduo
TOL_ESPECTRO = e4.TOL_CAMINHOS # |λ| numpy × raízes de Faddeev–LeVerrier
TOL_TABELA1 = e3.TOL_TABELA1


# ------------------------------------------------------------ treino

def _arrays(serie: comum.Serie) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = serie.dados
    return d["ordinal"].to_numpy(np.int64), d["nivel"].to_numpy(np.int64), d["SE"].to_numpy(np.int64)


def contagens_por_pares(ordinal: np.ndarray, nivel: np.ndarray, se: np.ndarray, se_min_origem: int = 0,
                        se_max_origem: int = 999999, se_min_chegada: int = 0,
                        se_max_chegada: int = 999999) -> tuple[np.ndarray, int]:
    """Contagens de transições válidas por pares na série completa, filtrando pelas SE (segundo caminho, numpy).

    Par válido: semanas consecutivas no calendário (ordinal + 1), ambas com
    nível; entra se a SE de origem está em [se_min_origem, se_max_origem] e a
    de chegada em [se_min_chegada, se_max_chegada].

    Returns:
        (C 4×4, maior SE de chegada entre os pares contados; 0 se nenhum).
    """
    k = np.flatnonzero((np.diff(ordinal) == 1) & (nivel[:-1] >= 1) & (nivel[1:] >= 1)
                       & (se[:-1] >= se_min_origem) & (se[:-1] <= se_max_origem)
                       & (se[1:] >= se_min_chegada) & (se[1:] <= se_max_chegada))
    C = np.zeros((N_ESTADOS, N_ESTADOS))
    np.add.at(C, (nivel[k] - 1, nivel[k + 1] - 1), 1.0)
    return C, int(se[k + 1].max()) if k.size else 0


def contagens_treino(serie: comum.Serie) -> np.ndarray:
    """C de treino pelo caminho C: ``mk_count_transitions`` sobre as semanas com SE <= 202252."""
    o, nv, se = _arrays(serie)
    m = se <= SE_FIM_TREINO
    return cbind.count_transitions(nv[m], o[m])[0]


def com_teste_alterado(serie: comum.Serie) -> comum.Serie:
    """Cópia da série com os níveis do teste trocados (nível → 5 − nível), para o teste de vazamento."""
    d = serie.dados.copy()
    m = (d["SE"] >= SE_INICIO_TESTE) & (d["nivel"] >= 1)
    d.loc[m, "nivel"] = 5 - d.loc[m, "nivel"]
    return comum.Serie(serie.geocode, serie.municipio, d, serie.linhas_recebidas, serie.descartadas)


def modelo_treino(serie: comum.Serie) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(C_treino, P̂_treino, π_treino) — somente com transições de 2015–2022 (caminho C)."""
    C = contagens_treino(serie)
    P = cbind.estimate_P(C, 0.0)
    return C, P, cbind.stationary_solve(P)


# ------------------------------------------------------------ teste

def pares_teste(serie: comum.Serie, h: int) -> pd.DataFrame:
    """Pares (t, t + h) do teste: SE de t >= 202301, t e t + h (ordinal + h) com nível.

    Returns:
        DataFrame com ``SE_origem``, ``SE_alvo``, ``x`` (nível em t) e ``y`` (nível em t + h).
    """
    o, nv, se = _arrays(serie)
    pos = {int(a): k for k, a in enumerate(o)}
    linhas = []
    for k in np.flatnonzero((se >= SE_INICIO_TESTE) & (nv >= 1)):
        j = pos.get(int(o[k]) + h)
        if j is not None and nv[j] >= 1:
            linhas.append((int(se[k]), int(se[j]), int(nv[k]), int(nv[j])))
    return pd.DataFrame(linhas, columns=["SE_origem", "SE_alvo", "x", "y"])


def matriz_previsao(metodo: str, P: np.ndarray, pi: np.ndarray, h: int) -> np.ndarray:
    """Linha x − 1 = previsão dada X_t = x (Eqs. E7.1–E7.3): P^h (C, ``mk_matpow``), I ou 1π."""
    if metodo == "cadeia":
        return cbind.matpow(P, h)[0]
    if metodo == "persistencia":
        return np.eye(N_ESTADOS)
    if metodo == "climatologia":
        return np.tile(pi, (N_ESTADOS, 1))
    raise ValueError(f"método desconhecido: {metodo}")


def cadeia_numpy(P: np.ndarray, x: np.ndarray, h: int) -> np.ndarray:
    """e_{x_t} P^h por h produtos vetor-linha × matriz, todas as semanas de uma vez (segundo caminho)."""
    p = np.eye(N_ESTADOS)[np.asarray(x) - 1]
    for _ in range(h):
        p = p @ P
    return p


def pontuar(p: np.ndarray, y: np.ndarray, piso: float = PISO) -> dict[str, object]:
    """Brier multicategoria e pontuação logarítmica com piso, semana a semana (Eqs. E7.4–E7.5).

    Returns:
        Dicionário com ``brier``, ``log`` (médias), ``semanas_no_piso``
        (p_t(y) < piso), ``parcela_piso_log`` (parte de ``log`` devida a elas)
        e as séries por semana ``brier_t`` e ``log_t``.
    """
    y = np.asarray(y)
    e = np.eye(p.shape[1])[y - 1]
    py = p[np.arange(y.size), y - 1]
    brier_t = ((p - e) ** 2).sum(axis=1)
    log_t = -np.log(np.maximum(py, piso))
    no_piso = py < piso
    return {"brier": float(brier_t.mean()), "log": float(log_t.mean()), "semanas_no_piso": int(no_piso.sum()),
            "parcela_piso_log": float(log_t[no_piso].sum() / y.size), "brier_t": brier_t, "log_t": log_t}


def contagens_defasadas(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """N^(h)_xy = nº de pares do teste com X_t = x e X_{t+h} = y."""
    N = np.zeros((N_ESTADOS, N_ESTADOS))
    np.add.at(N, (np.asarray(x) - 1, np.asarray(y) - 1), 1.0)
    return N


def pontuar_por_contagens(F: np.ndarray, N: np.ndarray, piso: float = PISO) -> tuple[float, float]:
    """Brier e logarítmica pela matriz de previsão F e pelas contagens defasadas N^(h) (Eq. E7.6, segundo caminho).

    BS = (1/T) Σ_xy N_xy ||F_x − e_y||² e LS = −(1/T) Σ_xy N_xy ln max(F_xy, piso).
    """
    T = N.sum()
    dist = np.array([[float(((F[x] - np.eye(N_ESTADOS)[yy]) ** 2).sum()) for yy in range(N_ESTADOS)]
                     for x in range(N_ESTADOS)])
    return float((N * dist).sum() / T), float((N * -np.log(np.maximum(F, piso))).sum() / T)


def bootstrap_blocos(d: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT, bloco: int = BLOCO,
                     confianca: float = 0.95) -> tuple[float, float]:
    """IC percentil da média de ``d`` por bootstrap de blocos circulares (Politis e Romano), decisão A37.

    Cada réplica junta ceil(T/bloco) blocos de ``bloco`` semanas consecutivas
    (com volta ao início) a partir de posições sorteadas e corta em T.
    """
    d = np.asarray(d, dtype=np.float64)
    T = d.size
    n_blocos = -(-T // bloco)
    inicios = rng.integers(0, T, size=(n_boot, n_blocos))
    idx = ((inicios[:, :, None] + np.arange(bloco)) % T).reshape(n_boot, -1)[:, :T]
    medias = d[idx].mean(axis=1)
    a = 1.0 - confianca
    return float(np.quantile(medias, a / 2)), float(np.quantile(medias, 1 - a / 2))


# ------------------------------------------------------------ análise de um município

def analisar(nome: str, serie: comum.Serie, rng: np.random.Generator) -> dict[str, object]:
    """Treino, previsões, pontuações, diferenças com bootstrap e verificações de um município."""
    v = comum.linha_verificacao
    o, nv, se = _arrays(serie)
    C, P, pi = modelo_treino(serie)
    C_np, se_max = contagens_por_pares(o, nv, se, se_max_chegada=SE_FIM_TREINO)
    P_np = ref.estimar_P(C_np, 0.0)
    pi_np = ref.estacionaria_autovetor(P_np)
    C_alt, P_alt, pi_alt = modelo_treino(com_teste_alterado(serie))
    C_total, _ = cbind.count_transitions(nv, o)
    C_teste, _ = contagens_por_pares(o, nv, se, se_min_origem=SE_INICIO_TESTE)
    C_front, _ = contagens_por_pares(o, nv, se, se_max_origem=SE_FIM_TREINO, se_min_chegada=SE_INICIO_TESTE)
    lam = ref.espectro(P)
    raizes, dif_esp = e4.emparelhar(lam, np.roots(e4.faddeev_leverrier(P)[::-1]))
    meia_vida_completa = ref.meia_vida(cbind.estimate_P(C_total, 0.0))

    verif = [
        v("treino: C (mk_count_transitions, SE <= 202252) × numpy (pares com SE de chegada <= 202252)", nome,
          "C", "numpy", int(C.sum()), int(C_np.sum()), 0.0, discrepancia=float(np.abs(C - C_np).max())),
        v("treino: maior SE de chegada nas transições de treino <= 202252", nome, "pares", "fim do treino",
          se_max, SE_FIM_TREINO, 0.0, discrepancia=0.0 if se_max <= SE_FIM_TREINO else 1.0),
        v("sem vazamento: P̂_treino e π_treino idênticos com os níveis do teste trocados (5 − nível)", nome,
          "original", "teste alterado", "sim", "sim" if np.array_equal(P, P_alt) and np.array_equal(pi, pi_alt)
          and np.array_equal(C, C_alt) else "não"),
        v("contabilidade: C (2015–2025) = C_treino + C_fronteira + C_teste", nome, "C completo", "soma",
          int(C_total.sum()), int((C + C_front + C_teste).sum()), 0.0,
          discrepancia=float(np.abs(C_total - (C + C_front + C_teste)).max())),
        v("treino: P̂ (mk_estimate_P) × numpy", nome, "C", "numpy", e2._texto_vetor(P.ravel()),
          e2._texto_vetor(P_np.ravel()), TOL_PREVISAO, discrepancia=float(np.abs(P - P_np).max())),
        v("climatologia: π_treino (mk_stationary_solve) × autovetor (numpy.linalg.eig)", nome, "C", "numpy",
          e2._texto_vetor(pi), e2._texto_vetor(pi_np), TOL_PI, discrepancia=float(np.abs(pi - pi_np).max())),
        v("climatologia: resíduo ||π_treino P̂ − π_treino||_1", nome, "C", "0", float(np.abs(pi @ P - pi).sum()),
          0.0, TOL_PI),
        v("espectro de P̂_treino: numpy.linalg.eigvals × raízes de Faddeev–LeVerrier", nome, "numpy eigvals",
          "Faddeev–LeVerrier", e2._texto_vetor(np.abs(lam)), e2._texto_vetor(np.abs(raizes)), TOL_ESPECTRO,
          discrepancia=dif_esp),
    ]

    linhas_pont, linhas_ano, linhas_dif, linhas_prev, resumo_h = [], [], [], [], {}
    for h in HORIZONTES:
        pares = pares_teste(serie, h)
        x, y = pares["x"].to_numpy(), pares["y"].to_numpy()
        Nh = contagens_defasadas(x, y)
        F = {m: matriz_previsao(m, P, pi, h) for m in METODOS}
        prev = {m: F[m][x - 1] for m in METODOS}
        p_np = cadeia_numpy(P, x, h)
        pont = {m: pontuar(prev[m], y) for m in METODOS}
        por_contagem = {m: pontuar_por_contagens(F[m], Nh) for m in METODOS}
        mudou = float(np.mean(x != y))

        for m in METODOS:
            verif.append(v(f"h = {h}: cada previsão soma 1 e é >= 0 ({m})", nome, m, "1",
                           float(prev[m].sum(axis=1).max()), 1.0, TOL_PREVISAO,
                           discrepancia=max(float(np.abs(prev[m].sum(axis=1) - 1.0).max()),
                                            max(0.0, -float(prev[m].min())))))
        verif += [
            v(f"h = {h}: cadeia e_x P̂^h — C (mk_matpow) × numpy (h produtos vetor × matriz)", nome, "C", "numpy",
              float(np.abs(prev["cadeia"]).max()), float(np.abs(p_np).max()), TOL_PREVISAO,
              discrepancia=float(np.abs(prev["cadeia"] - p_np).max())),
            v(f"h = {h}: Brier e log por semana × por contagens defasadas N^(h) (3 métodos)", nome, "por semana",
              "N^(h)", e2._texto_vetor([pont[m][k] for m in METODOS for k in ("brier", "log")]),
              e2._texto_vetor([por_contagem[m][i] for m in METODOS for i in (0, 1)]), TOL_PONTUACAO,
              discrepancia=max(max(abs(pont[m]["brier"] - por_contagem[m][0]), abs(pont[m]["log"] - por_contagem[m][1]))
                               for m in METODOS)),
            v(f"h = {h}: persistência — BS = 2·f e LS = −ln(10⁻⁶)·f (f = fração de X_t+h ≠ X_t)", nome, "pontuar",
              "forma fechada", e2._texto_vetor([pont["persistencia"]["brier"], pont["persistencia"]["log"]]),
              e2._texto_vetor([2 * mudou, -np.log(PISO) * mudou]), TOL_PONTUACAO,
              discrepancia=max(abs(pont["persistencia"]["brier"] - 2 * mudou),
                               abs(pont["persistencia"]["log"] + np.log(PISO) * mudou))),
            v(f"h = {h}: pares do teste com SE de origem >= 202301", nome, "pares", "início do teste",
              int(pares["SE_origem"].min()), SE_INICIO_TESTE, 0.0,
              discrepancia=0.0 if pares["SE_origem"].min() >= SE_INICIO_TESTE else 1.0),
        ]

        for m in METODOS:
            linhas_pont.append({"municipio": nome, "h": h, "metodo": m, "semanas": int(y.size),
                                "brier": pont[m]["brier"], "log": pont[m]["log"],
                                "semanas_no_piso": pont[m]["semanas_no_piso"],
                                "parcela_piso_log": pont[m]["parcela_piso_log"],
                                "brier_skill_vs_climatologia": 1 - pont[m]["brier"] / pont["climatologia"]["brier"],
                                "brier_skill_vs_persistencia": 1 - pont[m]["brier"] / pont["persistencia"]["brier"],
                                "log_skill_vs_climatologia": 1 - pont[m]["log"] / pont["climatologia"]["log"]})
            ano = pares["SE_alvo"].to_numpy() // 100
            for a in np.unique(ano):
                s = ano == a
                linhas_ano.append({"municipio": nome, "h": h, "metodo": m, "ano_alvo": int(a), "semanas": int(s.sum()),
                                   "brier": float(pont[m]["brier_t"][s].mean()), "log": float(pont[m]["log_t"][s].mean()),
                                   "semanas_no_piso": int((prev[m][s, y[s] - 1] < PISO).sum())})
        for pontuacao in ("brier", "log"):
            for r in REFERENCIAS:
                d = pont["cadeia"][f"{pontuacao}_t"] - pont[r][f"{pontuacao}_t"]
                inf, sup = bootstrap_blocos(d, rng)
                linhas_dif.append({"municipio": nome, "h": h, "pontuacao": pontuacao, "referencia": r,
                                   "diferenca_media": float(d.mean()), "ic95_inf": inf, "ic95_sup": sup,
                                   "cadeia_melhor": bool(sup < 0), "referencia_melhor": bool(inf > 0)})
        prev_df = pares.rename(columns={"x": "nivel_origem", "y": "nivel_observado"}).assign(municipio=nome, h=h)
        for j in range(N_ESTADOS):
            prev_df[f"p{j + 1}"] = prev["cadeia"][:, j]
        prev_df["p_observado"] = prev["cadeia"][np.arange(y.size), y - 1]
        linhas_prev.append(prev_df)
        resumo_h[h] = {"semanas": int(y.size), "lambda2_h": float(np.abs(lam[1]) ** h),
                       "dist_media": float(np.abs(prev["cadeia"] - pi).sum(axis=1).mean())}

    tabela_P = pd.DataFrame([{"municipio": nome, "de": i + 1, "para": j + 1, "C_treino": int(C[i, j]),
                              "P_treino": P[i, j]} for i in range(N_ESTADOS) for j in range(N_ESTADOS)])
    resumo = {"municipio": nome, "transicoes_treino": int(C.sum()), "transicoes_fronteira": int(C_front.sum()),
              "transicoes_teste": int(C_teste.sum()), "zeros_em_C_treino": int((C == 0).sum()),
              "pi_treino": e2._texto_vetor(pi), "modulo_lambda2_treino": float(np.abs(lam[1])),
              "meia_vida_treino": ref.meia_vida(P), "meia_vida_dados_completos": meia_vida_completa}
    for h in HORIZONTES:
        resumo[f"semanas_h{h}"] = resumo_h[h]["semanas"]
        resumo[f"modulo_lambda2_h{h}"] = resumo_h[h]["lambda2_h"]
        resumo[f"dist_media_previsao_pi_h{h}"] = resumo_h[h]["dist_media"]
    colunas_prev = ["municipio", "h", "SE_origem", "SE_alvo", "nivel_origem", "nivel_observado",
                    "p1", "p2", "p3", "p4", "p_observado"]
    return {"P": tabela_P, "pontuacoes": pd.DataFrame(linhas_pont), "por_ano": pd.DataFrame(linhas_ano),
            "diferencas": pd.DataFrame(linhas_dif), "previsoes": pd.concat(linhas_prev, ignore_index=True)[colunas_prev],
            "resumo": resumo, "pi": pi, "verificacoes": verif}


def verificar_tabela1() -> list[dict[str, object]]:
    """Previsão da cadeia com P_ref: e1 P^4 da Tabela 1 (C e numpy) e climatologia = π da Tabela 1."""
    v = comum.linha_verificacao
    F = matriz_previsao("cadeia", e3.P_REF, e3.PI_TABELA1, 4)[0]
    p_np = cadeia_numpy(e3.P_REF, np.array([1]), 4)[0]
    pi = cbind.stationary_solve(e3.P_REF)
    return [
        v("Tabela 1: previsão da cadeia e1 P^4 (C, mk_matpow)", "pref", "C", "Tabela 1", e2._texto_vetor(F),
          e2._texto_vetor(e4.E1_P4_TABELA1), TOL_TABELA1, discrepancia=float(np.abs(F - e4.E1_P4_TABELA1).max())),
        v("Tabela 1: previsão da cadeia e1 P^4 (numpy, 4 produtos)", "pref", "numpy", "Tabela 1",
          e2._texto_vetor(p_np), e2._texto_vetor(e4.E1_P4_TABELA1), TOL_TABELA1,
          discrepancia=float(np.abs(p_np - e4.E1_P4_TABELA1).max())),
        v("Tabela 1: climatologia π (mk_stationary_solve)", "pref", "C", "Tabela 1", e2._texto_vetor(pi),
          e2._texto_vetor(e3.PI_TABELA1), TOL_TABELA1, discrepancia=float(np.abs(pi - e3.PI_TABELA1).max())),
    ]


# ------------------------------------------------------------ figura

def figura_2024(previsoes: pd.DataFrame, pis: Mapping[str, np.ndarray], base: Path) -> list[Path]:
    """2024: Pr(nível 4) prevista pela cadeia com h = 4 (painel de cima) e nível observado (painel de baixo).

    O eixo x é a semana-alvo (a semana prevista, t + 4). Sombreado no painel de
    cima: semanas-alvo observadas no nível 4. Linha tracejada: climatologia π_4.
    """
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(2, len(MUNICIPIOS), figsize=(6.3, 3.6), sharex=True, sharey="row",
                                  gridspec_kw={"height_ratios": [1.6, 1.0]}, constrained_layout=True)
        for col, nome in enumerate(MUNICIPIOS):
            s = previsoes[(previsoes["municipio"] == nome) & (previsoes["h"] == H_FIGURA)
                          & (previsoes["SE_alvo"] // 100 == ANO_FIGURA)]
            sem = (s["SE_alvo"] % 100).to_numpy()
            obs = s["nivel_observado"].to_numpy()
            topo, base_ax = eixos[0, col], eixos[1, col]
            for w in sem[obs == 4]:
                topo.axvspan(w - 0.5, w + 0.5, color="0.88", linewidth=0, zorder=0)
            topo.plot(sem, s["p4"], color="black", linewidth=1.0, marker="o", markersize=2.5,
                      label=r"cadeia: $\Pr(X_{t+4} = 4 \mid X_t)$")
            topo.axhline(pis[nome][3], color="0.45", linewidth=1.0, linestyle="--", label=r"climatologia: $\pi_4$")
            topo.set_title(NOMES[nome], fontsize=8)
            topo.set_ylim(0.0, 1.0)
            topo.yaxis.set_major_formatter(formatador_virgula(1))
            base_ax.step(sem, obs, where="mid", color="black", linewidth=1.0)
            base_ax.set_yticks([1, 2, 3, 4])
            base_ax.set_ylim(0.5, 4.5)
            base_ax.set_xlabel(f"semana epidemiológica de {ANO_FIGURA} (semana prevista)")
        eixos[0, 0].set_ylabel("prob. do nível 4")
        eixos[1, 0].set_ylabel("nível observado")
        alca, rot = eixos[0, 0].get_legend_handles_labels()
        alca.append(plt.Rectangle((0, 0), 1, 1, color="0.88"))
        rot.append("semana observada no nível 4")
        fig.legend(alca, rot, frameon=False, fontsize=6, ncol=3, loc="outside lower center")
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.12g")
    return caminho


def main(destino: Path = comum.DIR_RESULTS, manifesto: Path = comum.MANIFESTO,
         raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 7 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    series = comum.carregar_series(manifesto, raiz)
    rng = np.random.default_rng(comum.SEMENTE)  # um gerador, usado na ordem Serra, escolhido
    analises = {nome: analisar(nome, series[geo], rng) for nome, geo in MUNICIPIOS.items()}

    def juntar(chave: str) -> pd.DataFrame:
        return pd.concat([a[chave] for a in analises.values()], ignore_index=True)

    _csv(juntar("P"), tabelas / "e7_P_treino.csv")
    pont = juntar("pontuacoes")
    _csv(pont, tabelas / "e7_pontuacoes.csv")
    _csv(juntar("por_ano"), tabelas / "e7_pontuacoes_por_ano.csv")
    _csv(juntar("diferencas"), tabelas / "e7_diferencas.csv")
    previsoes = juntar("previsoes")
    _csv(previsoes, tabelas / "e7_previsoes.csv")
    _csv(pd.DataFrame([a["resumo"] for a in analises.values()]), tabelas / "e7_resumo.csv")
    ver = pd.DataFrame([x for a in analises.values() for x in a["verificacoes"]] + verificar_tabela1(),
                       columns=comum.COLUNAS_VERIFICACAO)
    _csv(ver, tabelas / "verificacao_e7.csv")
    figura_2024(previsoes, {n: a["pi"] for n, a in analises.items()}, figuras / "e7_previsao_2024")

    melhor = pont.loc[pont.groupby(["municipio", "h"])["brier"].idxmin()]
    resumo = {"verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
              "melhor_brier": {f"{m}, h={h}": met for m, h, met in zip(melhor["municipio"], melhor["h"], melhor["metodo"])}}
    print(f"[etapa7] {resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas; "
          f"menor Brier por (município, h): {resumo['melhor_brier']}.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 7: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e7.csv)")
    return resumo


if __name__ == "__main__":
    main()
# [/IA]
