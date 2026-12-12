# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 5: permanência, durações × geométrica, primeira passagem e Kac
"""Etapa 5 — Quanto tempo se fica e quanto se demora a chegar?

Executada por ``run_all.py`` depois das Etapas 1–4. Usa P̂ de máxima
verossimilhança (α = 0, decisão A19) de Serra, do escolhido (Vitória) e do
ES agregado.

* Permanência: a duração de uma visita ao nível i é geométrica,
  Pr(D = d) = p_ii^{d−1}(1 − p_ii), com média 1/(1 − p_ii). As corridas
  observadas (semanas consecutivas no mesmo nível) são contadas dentro dos
  trechos de semanas consecutivas com nível; corridas que tocam o início ou o
  fim de um trecho (início/fim da série, lacuna ou semana sem nível) são
  censuradas e excluídas.
* Nível 4: histograma das durações completas × geométrica, com teste
  qui-quadrado (p-valor assintótico, ``scipy.stats.chi2.sf``, e p-valor de
  Monte Carlo sob o modelo).
* M = (m_ij): quatro sistemas 3×3 em C (``mk_first_passage``) e, como
  segundo caminho, a matriz fundamental Z = (I − P + 1π)⁻¹ (numpy,
  ``markov.primeira_passagem_Z``); fórmula de Kac m_jj = 1/π_j
  (``mk_kac_check``); constante de Kemeny Σ_{j≠i} π_j m_ij, que não depende
  de i e vale Σ_{k>=2} 1/(1 − λ_k) (liga M ao espectro da Etapa 4).
* Primeira passagem empírica 1 → 4 e 4 → 1: de cada semana no nível de
  partida até a primeira semana posterior no nível de chegada, no mesmo
  trecho; partidas sem chegada no trecho são censuradas. Como a censura e a
  sobreposição das partidas afetam a média empírica, ela é comparada também
  com a distribuição da mesma estatística em séries simuladas de P̂ com a
  mesma estrutura de trechos (bootstrap paramétrico, ``default_rng(2026)``).

Saídas: ``results/tabelas/e5_permanencia.csv``, ``e5_duracoes_nivel4.csv``,
``e5_qui_quadrado_nivel4.csv``, ``e5_M.csv``, ``e5_primeira_passagem.csv``,
``e5_kemeny.csv``, ``verificacao_e5.csv`` e
``results/figuras/e5_duracoes_nivel4.{pdf,png}``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.stats import chi2

if __package__ in (None, ""):  # execução como script: python src/etapa5.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import etapa2 as e2  # noqa: E402
from src import etapa3 as e3  # noqa: E402
from src import markov as ref  # noqa: E402
from src.graficos import ESTILO, plt, salvar_figura  # noqa: E402

MATRIZES = e2.MATRIZES
NOMES = e2.NOMES
N_ESTADOS = len(comum.NIVEIS)
NIVEL_HIST = 4
DURACAO_MAX_HIST = 30          # barras 1..30 e "31 ou mais"
MIN_ESPERADO = 5.0             # regra usual do qui-quadrado: frequência esperada >= 5 por classe
PASSAGENS = ((1, 4), (4, 1))
N_SIM = 500                    # séries simuladas por matriz (bootstrap paramétrico)
TOL_ENUNCIADO = 1e-10          # Kac (enunciado)
TOL_CAMINHOS = 1e-10           # M por sistemas (C) × Z (numpy); Kemeny × espectro
TOL_IDENTIDADE = 1e-9          # identidades de contagem em ponto flutuante
TOL_TABELA1 = e3.TOL_TABELA1
M_TABELA1 = {(1, 4): 46.873065, (4, 1): 17.035647}
MJJ_TABELA1 = np.array([2.004128, 4.855455, 5.743011, 8.267802])


# ------------------------------------------------------------ corridas e passagens

def trechos_niveis(serie: comum.Serie) -> list[np.ndarray]:
    """Níveis da série partidos em trechos de semanas consecutivas, todas com nível."""
    d = serie.dados[serie.dados["nivel"] >= 1]
    o, nv = d["ordinal"].to_numpy(), d["nivel"].to_numpy()
    if o.size == 0:
        return []
    cortes = np.flatnonzero(np.diff(o) != 1) + 1
    return [x.astype(np.int64) for x in np.split(nv, cortes)]


def corridas(nv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Corridas maximais de um trecho: (nível, duração, censurada no início, censurada no fim)."""
    nv = np.asarray(nv)
    if nv.size == 0:
        vazio = np.array([], dtype=np.int64)
        return vazio, vazio, vazio.astype(bool), vazio.astype(bool)
    inicio = np.concatenate(([0], np.flatnonzero(np.diff(nv) != 0) + 1))
    fim = np.concatenate((inicio[1:], [nv.size]))
    return nv[inicio], fim - inicio, inicio == 0, fim == nv.size


def passagens(nv: np.ndarray, i: int, j: int) -> tuple[np.ndarray, int]:
    """Tempos até a primeira chegada a j a partir de cada semana em i (no mesmo trecho).

    Returns:
        (tempos das partidas com chegada, nº de partidas censuradas).
    """
    nv = np.asarray(nv)
    partidas, chegadas = np.flatnonzero(nv == i), np.flatnonzero(nv == j)
    k = np.searchsorted(chegadas, partidas, side="right")
    ok = k < chegadas.size
    return chegadas[k[ok]] - partidas[ok], int(np.count_nonzero(~ok))


@dataclass
class Estatisticas:
    """Corridas e passagens de um conjunto de trechos."""

    completas: dict[int, np.ndarray] = field(default_factory=dict)   # nível -> durações completas
    censuradas: dict[int, int] = field(default_factory=dict)         # nível -> nº de corridas censuradas
    semanas: dict[int, int] = field(default_factory=dict)            # nível -> soma de todas as durações
    saidas: dict[int, int] = field(default_factory=dict)             # nível -> corridas sem censura no fim
    passagens: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    passagens_censuradas: dict[tuple[int, int], int] = field(default_factory=dict)


def estatisticas(trechos: Sequence[np.ndarray]) -> Estatisticas:
    """Corridas por nível e tempos de primeira passagem de :data:`PASSAGENS`."""
    partes = [corridas(t) for t in trechos]
    if partes:
        niv, dur, ci, cf = (np.concatenate([parte[k] for parte in partes]) for k in range(4))
    else:
        niv = dur = np.array([], dtype=np.int64)
        ci = cf = np.array([], dtype=bool)
    e = Estatisticas()
    for k in comum.NIVEIS:
        sel = niv == k
        e.completas[k] = dur[sel & ~ci & ~cf]
        e.censuradas[k] = int(np.count_nonzero(sel & (ci | cf)))
        e.semanas[k] = int(dur[sel].sum())
        e.saidas[k] = int(np.count_nonzero(sel & ~cf))
    for par in PASSAGENS:
        res = [passagens(t, *par) for t in trechos]
        e.passagens[par] = np.concatenate([r[0] for r in res]) if res else np.array([], dtype=np.int64)
        e.passagens_censuradas[par] = int(sum(r[1] for r in res))
    return e


# ------------------------------------------------------------ geométrica e qui-quadrado

def classes_qui_quadrado(n: int, p: float, d_max: int = 200, minimo: float = MIN_ESPERADO) -> list[tuple[int, int]]:
    """Classes [a, b] de duração (b = 0 indica "a ou mais") com frequência esperada >= ``minimo``.

    Começa com classes unitárias 1..d_max e uma classe aberta; funde da cauda
    para a cabeça enquanto alguma classe tiver esperado < ``minimo``.
    """
    classes = [(d, d) for d in range(1, d_max + 1)] + [(d_max + 1, 0)]
    esp = esperados_geometrica(n, p, classes)
    while len(classes) > 1 and esp.min() < minimo:
        k = len(classes) - 1 if esp[-1] < minimo else int(np.argmin(esp))
        k = max(k, 1)
        a = classes[k - 1][0]
        classes[k - 1:k + 1] = [(a, classes[k][1])]
        esp = esperados_geometrica(n, p, classes)
    return classes


def esperados_geometrica(n: int, p: float, classes: Sequence[tuple[int, int]]) -> np.ndarray:
    """n · Pr(D ∈ [a, b]) com Pr(D = d) = p^{d−1}(1 − p); b = 0 é a classe aberta [a, ∞)."""
    return np.array([n * (p ** (a - 1) - (p ** b if b else 0.0)) for a, b in classes])


def observados(duracoes: np.ndarray, classes: Sequence[tuple[int, int]]) -> np.ndarray:
    """Contagem das durações em cada classe."""
    return np.array([np.count_nonzero((duracoes >= a) & ((duracoes <= b) if b else True)) for a, b in classes])


def qui_quadrado(duracoes: np.ndarray, p: float, classes: Sequence[tuple[int, int]]) -> float:
    """X² = Σ (O − E)²/E nas classes dadas."""
    E = esperados_geometrica(len(duracoes), p, classes)
    O = observados(duracoes, classes)
    return float(((O - E) ** 2 / E).sum())


# ------------------------------------------------------------ simulação

def simular_trechos(P: np.ndarray, trechos: Sequence[np.ndarray], n_sim: int,
                    rng: np.random.Generator) -> list[list[np.ndarray]]:
    """``n_sim`` réplicas da estrutura de trechos: mesmo nível inicial e mesmo comprimento.

    Cada trecho é simulado como cadeia de Markov com matriz P a partir do
    nível observado na sua primeira semana. Devolve, por réplica, a lista de
    trechos simulados (níveis 1..4, ``int8`` para conter a memória: no ES são
    500 × 78 × 574 semanas).
    """
    acum = np.cumsum(P, axis=1)
    acum[:, -1] = 1.0
    replicas: list[list[np.ndarray]] = [[] for _ in range(n_sim)]
    for t in trechos:
        X = np.empty((n_sim, t.size), dtype=np.int8)
        x = np.full(n_sim, t[0] - 1, dtype=np.int64)
        X[:, 0] = x
        for s in range(1, t.size):
            x = np.minimum((rng.random(n_sim)[:, None] >= acum[x]).sum(axis=1), N_ESTADOS - 1)
            X[:, s] = x
        for r in range(n_sim):
            replicas[r].append(X[r] + 1)
    return replicas


def _resumir(e: Estatisticas) -> Estatisticas:
    """Troca os vetores de tempos de passagem pelas médias (a réplica do ES teria ~31 mil tempos por par)."""
    e.passagens = {par: (float(t.mean()) if t.size else np.nan) for par, t in e.passagens.items()}
    return e


# ------------------------------------------------------------ análise de uma matriz

def _q(x: Sequence[float], q: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if x.size else np.nan


def analisar(nome: str, C: np.ndarray, trechos: Sequence[np.ndarray], rng: np.random.Generator) -> dict[str, object]:
    """Permanência, durações do nível 4, M, Kac, Kemeny e primeira passagem de uma matriz."""
    v = comum.linha_verificacao
    P = cbind.estimate_P(C, 0.0)
    pi = cbind.stationary_solve(P)
    M = cbind.first_passage(P)
    MZ = ref.primeira_passagem_Z(P, pi)
    obs = estatisticas(trechos)
    sims = [_resumir(estatisticas(t)) for t in simular_trechos(P, trechos, N_SIM, rng)]

    # permanência por nível
    perm = []
    for k in comum.NIVEIS:
        p = float(P[k - 1, k - 1])
        d = obs.completas[k]
        dp_sim = [float(np.std(s.completas[k], ddof=1)) if s.completas[k].size > 1 else np.nan for s in sims]
        media_sim = [float(s.completas[k].mean()) if s.completas[k].size else np.nan for s in sims]
        perm.append({"matriz": nome, "nivel": k, "p_ii": p, "permanencia_geometrica": 1.0 / (1.0 - p),
                     "dp_geometrico": np.sqrt(p) / (1.0 - p), "corridas_completas": int(d.size),
                     "corridas_censuradas": obs.censuradas[k],
                     "media_observada": float(d.mean()) if d.size else np.nan,
                     "dp_observado": float(np.std(d, ddof=1)) if d.size > 1 else np.nan,
                     "mediana_observada": float(np.median(d)) if d.size else np.nan,
                     "max_observado": int(d.max()) if d.size else 0,
                     "fracao_duracao_1_observada": float(np.mean(d == 1)) if d.size else np.nan,
                     "fracao_duracao_1_geometrica": 1.0 - p,
                     "media_sim_q025": _q(media_sim, 0.025), "media_sim_q975": _q(media_sim, 0.975),
                     "dp_sim_q025": _q(dp_sim, 0.025), "dp_sim_q975": _q(dp_sim, 0.975),
                     "dp_dentro_faixa_95": bool(d.size > 1 and _q(dp_sim, 0.025) <= np.std(d, ddof=1) <= _q(dp_sim, 0.975))})

    # histograma do nível 4 e qui-quadrado
    d4 = obs.completas[NIVEL_HIST]
    p44 = float(P[NIVEL_HIST - 1, NIVEL_HIST - 1])
    barras = [(d, d) for d in range(1, DURACAO_MAX_HIST + 1)] + [(DURACAO_MAX_HIST + 1, 0)]
    hist = pd.DataFrame({"matriz": nome, "duracao": [a for a, _ in barras],
                         "classe": [str(a) if b else f">= {a}" for a, b in barras],
                         "observado": observados(d4, barras), "esperado_geometrica": esperados_geometrica(d4.size, p44, barras)})
    classes = classes_qui_quadrado(int(d4.size), p44) if d4.size else []
    aplicavel = len(classes) >= 3
    if aplicavel:
        x2 = qui_quadrado(d4, p44, classes)
        gl = len(classes) - 2  # uma restrição (total) e um parâmetro estimado (p44)
        x2_sim = []
        for s in sims:
            ds = s.completas[NIVEL_HIST]
            if ds.size:
                ps = 1.0 - ds.size / float(ds.sum())  # EMV de p44 nas corridas completas simuladas
                x2_sim.append(qui_quadrado(ds, ps, classes))
        x2_sim = np.array(x2_sim)
        teste = {"matriz": nome, "corridas": int(d4.size), "p44": p44, "aplicavel": True,
                 "classes": "; ".join(str(a) if a == b else (f"{a}-{b}" if b else f">={a}") for a, b in classes),
                 "n_classes": len(classes), "X2": x2, "gl": gl, "p_assintotico": float(chi2.sf(x2, gl)),
                 "replicas_validas": int(x2_sim.size),
                 "p_monte_carlo": float((1 + np.count_nonzero(x2_sim >= x2)) / (1 + x2_sim.size))}
    else:
        teste = {"matriz": nome, "corridas": int(d4.size), "p44": p44, "aplicavel": False,
                 "classes": "; ".join(f"{a}" for a, _ in classes), "n_classes": len(classes), "X2": np.nan,
                 "gl": np.nan, "p_assintotico": np.nan, "replicas_validas": 0, "p_monte_carlo": np.nan}

    # M, Kac, Kemeny
    linhas_M = [{"matriz": nome, "de": i + 1, "para": j + 1, "m_sistemas_C": M[i, j], "m_Z_numpy": MZ[i, j],
                 "diferenca": M[i, j] - MZ[i, j], "um_sobre_pi_j": 1.0 / pi[j] if i == j else np.nan}
                for i in range(N_ESTADOS) for j in range(N_ESTADOS)]
    K_linhas = np.array([float((pi * M[i]).sum() - pi[i] * M[i, i]) for i in range(N_ESTADOS)])
    lam = np.linalg.eigvals(P)
    lam = lam[np.argsort(-np.abs(lam), kind="stable")]
    K_espectro = float(np.real((1.0 / (1.0 - lam[1:])).sum()))
    kemeny = {"matriz": nome, **{f"kemeny_partida_{i + 1}": K_linhas[i] for i in range(N_ESTADOS)},
              "kemeny_espectro": K_espectro}

    # primeira passagem empírica
    pp = []
    for (i, j) in PASSAGENS:
        T = obs.passagens[(i, j)]
        sim_m = [s.passagens[(i, j)] for s in sims]
        pp.append({"matriz": nome, "de": i, "para": j, "m_modelo": float(M[i - 1, j - 1]),
                   "partidas": int(T.size + obs.passagens_censuradas[(i, j)]),
                   "partidas_censuradas": obs.passagens_censuradas[(i, j)],
                   "media_empirica": float(T.mean()) if T.size else np.nan,
                   "mediana_empirica": float(np.median(T)) if T.size else np.nan,
                   "media_empirica_sim_media": float(np.nanmean(sim_m)),
                   "media_empirica_sim_q025": _q(sim_m, 0.025), "media_empirica_sim_q975": _q(sim_m, 0.975),
                   "dentro_faixa_95": bool(_q(sim_m, 0.025) <= (T.mean() if T.size else np.nan) <= _q(sim_m, 0.975))})

    # verificações
    n_i = C.sum(axis=1)
    verif = [
        v("Kac: max_j |m_jj − 1/π_j|", nome, "C mk_first_passage", "1/π_j (C mk_stationary_solve)",
          cbind.kac_check(M, pi), 0.0, TOL_ENUNCIADO),
        v("M: sistemas 3×3 (C) × matriz fundamental Z (numpy), i ≠ j", nome, "C mk_first_passage",
          "numpy (z_jj − z_ij)/π_j", float(np.abs(M - MZ)[~np.eye(N_ESTADOS, dtype=bool)].max()), 0.0, TOL_CAMINHOS),
        v("M satisfaz m_ij = 1 + Σ_{k≠j} p_ik m_kj (resíduo máximo)", nome, "M (C)", "equação (2)",
          float(np.abs(M - (1.0 + P @ (M - np.diag(np.diag(M))))).max()), 0.0, TOL_CAMINHOS),
        v("Kemeny: Σ_{j≠i} π_j m_ij igual para todo i e = Σ_{k>=2} 1/(1 − λ_k)", nome, "M (C) e π",
          "espectro (numpy eig)", e2._texto_vetor(K_linhas), K_espectro, TOL_CAMINHOS,
          discrepancia=float(np.abs(K_linhas - K_espectro).max())),
    ]
    for k in comum.NIVEIS:
        verif.append(v(f"nível {k}: Σ das durações de todas as corridas = semanas no nível", nome,
                       "corridas (série)", "ocupação (série)", obs.semanas[k],
                       int(sum(int(np.count_nonzero(t == k)) for t in trechos))))
        verif.append(v(f"nível {k}: corridas sem censura no fim = saídas Σ_{{j≠{k}}} n_{k}j", nome,
                       "corridas (série)", "C (contagens)", obs.saidas[k], float(n_i[k - 1] - C[k - 1, k - 1])))
        if obs.censuradas[k] == 0 and obs.completas[k].size:
            verif.append(v(f"nível {k} sem corridas censuradas: média observada = 1/(1 − p̂_{k}{k})", nome,
                           "média das corridas", "EMV geométrica", float(obs.completas[k].mean()),
                           1.0 / (1.0 - float(P[k - 1, k - 1])), TOL_IDENTIDADE))
    verif += [
        v("histograma do nível 4: Σ observados = corridas completas", nome, "histograma", "corridas",
          int(hist["observado"].sum()), int(d4.size)),
        v("histograma do nível 4: Σ esperados (com classe aberta) = corridas completas", nome,
          "geométrica", "corridas", float(hist["esperado_geometrica"].sum()), float(d4.size), TOL_IDENTIDADE),
    ]
    return {"permanencia": pd.DataFrame(perm), "histograma": hist, "teste": teste, "M": pd.DataFrame(linhas_M),
            "kemeny": kemeny, "passagens": pd.DataFrame(pp), "verificacoes": verif}


def verificar_tabela1() -> list[dict[str, object]]:
    """m14, m41 e m_jj da Tabela 1 por sistemas (C) e por Z (numpy)."""
    v = comum.linha_verificacao
    M = cbind.first_passage(e3.P_REF)
    MZ = ref.primeira_passagem_Z(e3.P_REF)
    pi = cbind.stationary_solve(e3.P_REF)
    linhas = []
    for (i, j), alvo in M_TABELA1.items():
        linhas.append(v(f"Tabela 1: m{i}{j} (sistemas, C)", "pref", "C mk_first_passage", "Tabela 1",
                        float(M[i - 1, j - 1]), alvo, TOL_TABELA1))
        linhas.append(v(f"Tabela 1: m{i}{j} (matriz fundamental Z)", "pref", "numpy Z", "Tabela 1",
                        float(MZ[i - 1, j - 1]), alvo, TOL_TABELA1))
    linhas.append(v("Tabela 1: m_jj = 1/π_j", "pref", "C mk_first_passage", "Tabela 1",
                    e2._texto_vetor(np.diag(M)), e2._texto_vetor(MJJ_TABELA1), TOL_TABELA1,
                    discrepancia=float(np.abs(np.diag(M) - MJJ_TABELA1).max())))
    linhas.append(v("Tabela 1: Kac", "pref", "C mk_kac_check", "0", cbind.kac_check(M, pi), 0.0, TOL_ENUNCIADO))
    return linhas


# ------------------------------------------------------------ figura

def figura_duracoes(hist: pd.DataFrame, testes: Mapping[str, Mapping[str, object]], base: Path) -> list[Path]:
    """Histograma das durações completas no nível 4 (barras) × geométrica (linha com marcadores)."""
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(1, len(MATRIZES), figsize=(6.3, 2.3), constrained_layout=True)
        for ax, nome in zip(eixos, MATRIZES):
            h = hist[hist["matriz"] == nome]
            ax.bar(h["duracao"], h["observado"], color="0.7", edgecolor="black", linewidth=0.4, width=0.8,
                   label="observado")
            fechadas = h["duracao"] <= DURACAO_MAX_HIST  # a classe aberta "≥ 31" não se liga às demais
            ax.plot(h.loc[fechadas, "duracao"], h.loc[fechadas, "esperado_geometrica"], color="black", linewidth=0.8,
                    marker="o", markersize=2.5, markerfacecolor="white", label="geométrica do modelo")
            ax.plot(h.loc[~fechadas, "duracao"], h.loc[~fechadas, "esperado_geometrica"], linestyle="none",
                    color="black", marker="o", markersize=2.5, markerfacecolor="white")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))  # contagens
            ax.set_xticks([1, 5, 10, 15, 20, 25, DURACAO_MAX_HIST + 1],
                          ["1", "5", "10", "15", "20", "25", f"≥{DURACAO_MAX_HIST + 1}"])
            t = testes[nome]
            n = t["corridas"]
            sub = f"{n} corridas" + (f"; X² = {t['X2']:.0f} ({int(t['gl'])} g.l.)" if t["aplicavel"] else "")
            ax.set_title(f"{NOMES[nome]}\n{sub}", fontsize=7)
            ax.set_xlabel("duração no nível 4 (semanas)")
        eixos[0].set_ylabel("corridas completas")
        fig.legend(*eixos[0].get_legend_handles_labels(), frameon=False, fontsize=6, ncol=2, loc="outside lower center")
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.12g")
    return caminho


def main(destino: Path = comum.DIR_RESULTS, manifesto: Path = comum.MANIFESTO,
         raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 5 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    series = comum.carregar_series(manifesto, raiz)
    cont = e2.contagens(series)
    grupos = {"serra": [series[comum.GEOCODE_SERRA]], "vitoria": [series[comum.GEOCODE_ESCOLHIDO]],
              "es": [series[g] for g in sorted(series)]}
    rng = np.random.default_rng(comum.SEMENTE)  # um gerador, usado na ordem Serra, escolhido, ES

    analises = {}
    for nome in MATRIZES:
        trechos = [t for s in grupos[nome] for t in trechos_niveis(s)]
        analises[nome] = analisar(nome, cont[nome].C, trechos, rng)

    _csv(pd.concat([a["permanencia"] for a in analises.values()], ignore_index=True), tabelas / "e5_permanencia.csv")
    hist = pd.concat([a["histograma"] for a in analises.values()], ignore_index=True)
    _csv(hist, tabelas / "e5_duracoes_nivel4.csv")
    _csv(pd.DataFrame([a["teste"] for a in analises.values()]), tabelas / "e5_qui_quadrado_nivel4.csv")
    _csv(pd.concat([a["M"] for a in analises.values()], ignore_index=True), tabelas / "e5_M.csv")
    _csv(pd.DataFrame([a["kemeny"] for a in analises.values()]), tabelas / "e5_kemeny.csv")
    _csv(pd.concat([a["passagens"] for a in analises.values()], ignore_index=True), tabelas / "e5_primeira_passagem.csv")
    ver = pd.DataFrame([x for a in analises.values() for x in a["verificacoes"]] + verificar_tabela1(),
                       columns=comum.COLUNAS_VERIFICACAO)
    _csv(ver, tabelas / "verificacao_e5.csv")
    figura_duracoes(hist, {n: a["teste"] for n, a in analises.items()}, figuras / "e5_duracoes_nivel4")

    resumo = {"verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
              "m14_m41": {n: (round(float(a["M"].query("de == 1 and para == 4")["m_sistemas_C"].iloc[0]), 2),
                              round(float(a["M"].query("de == 4 and para == 1")["m_sistemas_C"].iloc[0]), 2))
                          for n, a in analises.items()}}
    print(f"[etapa5] {resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas; "
          f"(m14, m41) em semanas: {resumo['m14_m41']}.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 5: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e5.csv)")
    return resumo


if __name__ == "__main__":
    main()
# [/IA]
