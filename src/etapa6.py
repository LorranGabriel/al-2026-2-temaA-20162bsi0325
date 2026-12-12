# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 6: cadeia absorvente, B = NR, episódios amarelo → vermelho e série de Neumann
"""Etapa 6 — Quando o amarelo acende, o vermelho virá?

Executada por ``run_all.py`` depois das Etapas 1–5. Usa P̂ de máxima
verossimilhança (α = 0, decisão A19) de Serra, do escolhido (Vitória) e do
ES agregado.

(a) Nível 4 absorvente: Q (níveis 1–3), N = (I − Q)⁻¹, t = N1 e
    Var = (2N − I)t − t∘t (Eqs. E6.1–E6.3) — caminho C (``mk_absorbing_split``,
    ``mk_fundamental``, ``mk_absorption_time``), caminho numpy
    (``markov.cadeia_absorvente``: t por ``numpy.linalg.solve`` com I − Q) e
    um terceiro caminho pela distribuição de T (Eq. E6.4):
    Pr(T > k) = (Q^k 1)_i, E[T] = Σ_k Pr(T > k), E[T²] = Σ_k (2k + 1) Pr(T > k).
    t também é conferido com a coluna 4 de M da Etapa 5 (primeira passagem).
(b) Transientes {2, 3}, absorventes {1, 4}: B = NR (C, ``mk_absorption_prob``)
    × solução de (I − Q)B = R (numpy) (Eq. E6.5); B1 = 1.
(c) Episódios nos dados: começam na entrada no nível 2 vindo do nível 1
    (transição válida 1 → 2, semanas consecutivas) e terminam na primeira
    visita a 1 ou a 4 no mesmo trecho; sem desfecho no trecho, o episódio é
    censurado (decisão A31). Pela propriedade forte de Markov, sob o modelo os
    desfechos são ensaios de Bernoulli independentes com p = b_24 (Eq. E6.6);
    intervalo exato de Clopper–Pearson (``scipy.stats.binomtest``, conferido
    pelos quantis da beta), intervalo de Wilson e teste binomial exato; como
    complemento, IC por bootstrap de anos (dependência entre episódios da
    mesma temporada, decisão A32) e a proporção por ano.
(d) N × somas parciais S_K = Σ_{k=0}^{K} Q^k (``mk_neumann_partial`` e soma
    incremental em numpy), com N − S_K = Q^{K+1}N e a cota
    ||N − S_K||_∞ <= ||Q^{K+1}||_∞ ||N||_∞ (Eq. E6.7); menor m com
    ||Q^m||_∞ < 1 (hipótese da Proposição 4).

Saídas: ``results/tabelas/e6_tempo_vermelho.csv``, ``e6_N.csv``, ``e6_B.csv``,
``e6_episodios.csv``, ``e6_episodios_resumo.csv``, ``e6_episodios_por_ano.csv``, ``e6_neumann.csv``,
``e6_resumo.csv``, ``verificacao_e6.csv``; figuras
``results/figuras/e6_episodios.{pdf,png}`` e ``e6_neumann.{pdf,png}``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

if __package__ in (None, ""):  # execução como script: python src/etapa6.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import etapa2 as e2  # noqa: E402
from src import etapa3 as e3  # noqa: E402
from src import etapa5 as e5  # noqa: E402
from src import markov as ref  # noqa: E402
from src.graficos import ESTILO, formatador_virgula, plt, salvar_figura  # noqa: E402

MATRIZES = e2.MATRIZES
NOMES = e2.NOMES
ABS_VERMELHO = np.array([0, 0, 0, 1])        # (a): nível 4 absorvente
ABS_VERDE_VERMELHO = np.array([1, 0, 0, 1])  # (b): níveis 1 e 4 absorventes
CONFIANCA = 0.95
HORIZONTE_ANO = 52                           # Pr(T > 52): um ano sem vermelho
K_MAX = 3000                                 # somas parciais de Neumann (ρ(Q) ≈ 0,98 exige milhares de termos)
K_GRADE = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000, 2500, 3000)
K_TABELA = 100                               # e6_neumann.csv: todo K <= 100, depois de 10 em 10
TOL_SERIE = 1e-15                            # parada da série Σ Pr(T > k)
TOL_CAMINHOS = 1e-10                         # C × numpy × série; t × m_i4
TOL_NEUMANN = 1e-9                           # S_K em C × numpy (até 3000 termos, entradas até ~75)
TOL_CONTRACAO = 1e-12                        # ||Q^m||_∞ < 1 − TOL_CONTRACAO (linha com soma 1 por arredondamento)
TOL_IDENTIDADE = 1e-12                       # B1 = 1
TOL_IC = 1e-12                               # Clopper–Pearson: binomtest × quantis da beta
N_BOOT = 2000                                # réplicas do bootstrap de anos (decisão A32)
TOL_TABELA1 = e3.TOL_TABELA1
T_TABELA1 = np.array([46.873065, 39.473684, 26.470588])
VAR_TABELA1 = np.array([1788.363542, 1732.320352, 1427.271899])
B_TABELA1 = np.array([[0.742718, 0.257282], [0.461165, 0.538835]])


# ------------------------------------------------------------ (a) tempo até o vermelho

def momentos_por_serie(Q: np.ndarray, tol: float = TOL_SERIE,
                       max_iter: int = 1_000_000) -> tuple[np.ndarray, np.ndarray, int]:
    """E[T] e Var[T] pela distribuição do tempo de absorção (terceiro caminho, sem N).

    Pr(T > k | início em i) = (Q^k 1)_i: a cadeia ainda não foi absorvida após
    k passos. Então E[T] = Σ_{k>=0} Pr(T > k) e E[T²] = Σ_{k>=0} (2k + 1) Pr(T > k)
    (Eq. E6.4). Soma até max_i Pr(T > k) < tol.

    Returns:
        (E[T], Var[T], nº de termos somados).

    Raises:
        RuntimeError: sem convergência em ``max_iter`` termos (ρ(Q) = 1).
    """
    u = np.ones(Q.shape[0])
    m1 = np.zeros(Q.shape[0])
    m2 = np.zeros(Q.shape[0])
    for k in range(max_iter):
        m1 += u
        m2 += (2 * k + 1) * u
        u = Q @ u
        if u.max() < tol:
            return m1, m2 - m1 ** 2, k + 1
    raise RuntimeError("série de momentos sem convergência")


# ------------------------------------------------------------ (c) episódios

def episodios(trechos: Sequence[np.ndarray], semanas: Sequence[np.ndarray] | None = None) -> pd.DataFrame:
    """Episódios "entra em 2 vindo de 1 → primeira visita a 1 ou a 4" em cada trecho.

    Args:
        trechos: níveis de trechos de semanas consecutivas, todas com nível.
        semanas: SE de cada semana dos trechos (opcional, para identificar o episódio).

    Returns:
        DataFrame com ``trecho``, ``inicio`` (posição da 1ª semana no nível 2),
        ``fim`` (posição da semana em 1 ou 4; −1 se censurado), ``duracao``
        (fim − inicio, em semanas; NaN se censurado) e ``desfecho`` (1, 4 ou
        0 = censurado); com ``semanas``, também ``SE_inicio`` e ``SE_fim``.
    """
    colunas = ["trecho", "inicio", "fim", "duracao", "desfecho"] + (["SE_inicio", "SE_fim"] if semanas is not None else [])
    linhas = []
    for k, t in enumerate(trechos):
        t = np.asarray(t)
        for ini in np.flatnonzero((t[:-1] == 1) & (t[1:] == 2)) + 1:
            alvo = np.flatnonzero(np.isin(t[ini:], (1, 4)))
            fim = int(ini + alvo[0]) if alvo.size else -1
            linha = {"trecho": k, "inicio": int(ini), "fim": fim,
                     "duracao": fim - int(ini) if fim >= 0 else np.nan,
                     "desfecho": int(t[fim]) if fim >= 0 else 0}
            if semanas is not None:
                linha["SE_inicio"] = int(semanas[k][ini])
                linha["SE_fim"] = int(semanas[k][fim]) if fim >= 0 else np.nan
            linhas.append(linha)
    return pd.DataFrame(linhas, columns=colunas)


def intervalo_clopper_pearson(x: int, n: int, confianca: float = CONFIANCA) -> tuple[float, float]:
    """Intervalo exato de Clopper–Pearson pelos quantis da beta (segundo caminho).

    Limites: Beta⁻¹(a/2; x, n − x + 1) e Beta⁻¹(1 − a/2; x + 1, n − x), com
    a = 1 − confiança; 0 se x = 0 e 1 se x = n.
    """
    a = 1.0 - confianca
    inf = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    sup = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return inf, sup


def episodios_por_ano(ep: pd.DataFrame) -> pd.DataFrame:
    """Episódios completos por ano da SE de início: total, terminados em 4 e proporção (exige ``SE_inicio``)."""
    completos = ep[ep["desfecho"] > 0]
    ano = (completos["SE_inicio"] // 100).astype(np.int64)
    g = pd.DataFrame({"ano": ano, "em4": (completos["desfecho"] == 4).astype(np.int64)}).groupby("ano")["em4"]
    tab = pd.DataFrame({"episodios": g.size(), "terminados_em_4": g.sum()}).reset_index()
    tab["proporcao_4"] = tab["terminados_em_4"] / tab["episodios"]
    return tab


def ic_bootstrap_anos(ep: pd.DataFrame, rng: np.random.Generator, n_boot: int = N_BOOT,
                      confianca: float = CONFIANCA) -> tuple[float, float]:
    """IC percentil da proporção terminada em 4 reamostrando anos de início (bootstrap por blocos, decisão A32).

    Episódios do mesmo ano (no ES, de municípios diferentes na mesma onda
    epidêmica) não são independentes; reamostrar anos inteiros, com reposição,
    preserva essa dependência. Cada réplica: proporção = Σ em 4 / Σ completos
    nos anos sorteados.
    """
    tab = episodios_por_ano(ep)
    if tab.empty:
        return np.nan, np.nan
    em4, tot = tab["terminados_em_4"].to_numpy(), tab["episodios"].to_numpy()
    idx = rng.integers(0, tot.size, size=(n_boot, tot.size))
    prop = em4[idx].sum(axis=1) / tot[idx].sum(axis=1)
    a = 1.0 - confianca
    return float(np.quantile(prop, a / 2)), float(np.quantile(prop, 1 - a / 2))


def resumir_episodios(nome: str, ep: pd.DataFrame, b24: float, duracao_modelo: float = np.nan,
                      rng: np.random.Generator | None = None) -> tuple[dict[str, object], tuple[float, float]]:
    """Contagens, proporção terminada em 4, IC de 95% (Clopper–Pearson e Wilson) e teste binomial exato.

    Censurados ficam fora da proporção (decisão A31); as colunas
    ``proporcao_4_se_censurados_em_1``/``_em_4`` dão as cotas inferior e
    superior caso todos os censurados tivessem terminado em 1 ou em 4.
    ``duracao_modelo`` é o tempo médio até a absorção em {1, 4} a partir do
    nível 2 (t_2 da cadeia com transientes {2, 3}), comparado à média das
    durações observadas dos episódios completos. Com ``rng`` e a coluna
    ``SE_inicio``, acrescenta o IC por bootstrap de anos (:func:`ic_bootstrap_anos`).

    Returns:
        (linha do resumo, IC de Clopper–Pearson pelos quantis da beta).
    """
    em4, em1 = int((ep["desfecho"] == 4).sum()), int((ep["desfecho"] == 1).sum())
    cens = int((ep["desfecho"] == 0).sum())
    n = em4 + em1
    linha = {"matriz": nome, "episodios": n, "terminados_em_4": em4, "terminados_em_1": em1,
             "censurados": cens, "proporcao_4": np.nan,
             "ic95_clopper_pearson_inf": np.nan, "ic95_clopper_pearson_sup": np.nan,
             "ic95_wilson_inf": np.nan, "ic95_wilson_sup": np.nan, "b_24_modelo": b24,
             "b_24_no_ic_clopper_pearson": False, "p_valor_binomial_exato": np.nan,
             "proporcao_4_se_censurados_em_1": em4 / (n + cens) if n + cens else np.nan,
             "proporcao_4_se_censurados_em_4": (em4 + cens) / (n + cens) if n + cens else np.nan,
             "duracao_media_observada": float(ep.loc[ep["desfecho"] > 0, "duracao"].mean()) if n else np.nan,
             "duracao_media_modelo": duracao_modelo, "ic95_bootstrap_anos_inf": np.nan,
             "ic95_bootstrap_anos_sup": np.nan}
    if rng is not None and "SE_inicio" in ep:
        linha["ic95_bootstrap_anos_inf"], linha["ic95_bootstrap_anos_sup"] = ic_bootstrap_anos(ep, rng)
    if n == 0:
        return linha, (np.nan, np.nan)
    teste = binomtest(em4, n, b24)
    cp = teste.proportion_ci(confidence_level=CONFIANCA, method="exact")
    wi = teste.proportion_ci(confidence_level=CONFIANCA, method="wilson")
    linha.update({"proporcao_4": em4 / n, "ic95_clopper_pearson_inf": cp.low, "ic95_clopper_pearson_sup": cp.high,
                  "ic95_wilson_inf": wi.low, "ic95_wilson_sup": wi.high,
                  "b_24_no_ic_clopper_pearson": bool(cp.low <= b24 <= cp.high),
                  "p_valor_binomial_exato": float(teste.pvalue)})
    return linha, intervalo_clopper_pearson(em4, n)


# ------------------------------------------------------------ (d) Neumann

def erros_neumann(Q: np.ndarray, N: np.ndarray, k_max: int = K_MAX) -> pd.DataFrame:
    """||N − S_K||_∞, ||Q^{K+1}||_∞ e a cota ||Q^{K+1}||_∞ ||N||_∞, K = 0..k_max (soma incremental em numpy).

    N − S_K = Σ_{k>K} Q^k = Q^{K+1} N (Eq. E6.7), daí a cota.
    """
    n = Q.shape[0]
    S, T = np.eye(n), np.eye(n)
    normaN = float(np.abs(N).sum(axis=1).max())
    linhas = []
    for K in range(k_max + 1):
        if K > 0:
            T = T @ Q
            S = S + T
        nq = float(np.abs(T @ Q).sum(axis=1).max())
        linhas.append({"K": K, "erro_inf": float(np.abs(N - S).sum(axis=1).max()), "norma_Q_K1": nq,
                       "cota": nq * normaN})
    return pd.DataFrame(linhas)


def menor_m_contracao(Q: np.ndarray, m_max: int = 100, tol: float = TOL_CONTRACAO) -> int | None:
    """Menor m com ||Q^m||_∞ < 1 − tol (hipótese da Proposição 4), por ``mk_neumann_partial`` (devolve ||Q^K||_∞)."""
    for m in range(1, m_max + 1):
        if cbind.neumann_partial(Q, m)[1] < 1.0 - tol:
            return m
    return None


# ------------------------------------------------------------ análise de uma matriz

def analisar(nome: str, C: np.ndarray, trechos: Sequence[np.ndarray], semanas: Sequence[np.ndarray] | None = None,
             rotulos: Sequence[object] | None = None, rng: np.random.Generator | None = None) -> dict[str, object]:
    """(a)–(d) para uma matriz de contagens ``C`` e os trechos de níveis que a geraram.

    Args:
        nome: rótulo da matriz (serra, vitoria, es, …).
        C: contagens de transição 4×4 (Etapa 2); P̂ = ``mk_estimate_P(C, 0)``.
        trechos: níveis dos trechos de semanas consecutivas (os mesmos de C).
        semanas: SE de cada semana dos trechos (opcional).
        rotulos: geocódigo de cada trecho (opcional).
        rng: gerador para o bootstrap de anos (exige ``semanas``; opcional).
    """
    v = comum.linha_verificacao
    P = cbind.estimate_P(C, 0.0)
    M = cbind.first_passage(P)
    a_c = cbind.absorbing_chain(P, ABS_VERMELHO)
    a_np = ref.cadeia_absorvente(P, ABS_VERMELHO)
    Q, N = a_c["Q"], a_c["N"]
    t_s, var_s, termos = momentos_por_serie(Q)
    um = np.ones(Q.shape[0])
    s52_c = cbind.matpow(Q, HORIZONTE_ANO)[0] @ um
    s52_np = np.linalg.matrix_power(Q, HORIZONTE_ANO) @ um
    b_c = cbind.absorbing_chain(P, ABS_VERDE_VERMELHO)
    b_np = ref.cadeia_absorvente(P, ABS_VERDE_VERMELHO)
    b24 = float(b_c["B"][0, 1])

    tempo = pd.DataFrame({"matriz": nome, "nivel_inicial": [1, 2, 3], "t_C": a_c["t"], "t_numpy": a_np["t"],
                          "t_serie": t_s, "m_i4_etapa5": M[:3, 3], "var_C": a_c["var"], "var_numpy": a_np["var"],
                          "var_serie": var_s, "dp": np.sqrt(a_c["var"]), "pr_T_maior_52_C": s52_c,
                          "pr_T_maior_52_numpy": s52_np})
    linhas_N = [{"matriz": nome, "absorventes": "4", "de": i + 1, "para": j + 1, "n_C": a_c["N"][i, j],
                 "n_numpy": a_np["N"][i, j]} for i in range(3) for j in range(3)]
    linhas_N += [{"matriz": nome, "absorventes": "1, 4", "de": i + 2, "para": j + 2, "n_C": b_c["N"][i, j],
                  "n_numpy": b_np["N"][i, j]} for i in range(2) for j in range(2)]
    linhas_B = [{"matriz": nome, "de": i + 2, "para": (1, 4)[j], "b_C": b_c["B"][i, j], "b_numpy": b_np["B"][i, j]}
                for i in range(2) for j in range(2)]

    # (c) episódios
    ep = episodios(trechos, semanas)
    if rotulos is not None:
        ep.insert(0, "geocode", [rotulos[k] for k in ep["trecho"]])
    ep.insert(0, "matriz", nome)
    resumo_ep, cp_beta = resumir_episodios(nome, ep, b24, float(b_c["t"][0]), rng)
    por_ano = episodios_por_ano(ep).assign(matriz=nome) if "SE_inicio" in ep else pd.DataFrame()
    entradas_12 = int(sum(np.count_nonzero((np.asarray(t)[:-1] == 1) & (np.asarray(t)[1:] == 2)) for t in trechos))

    # (d) Neumann
    neu = erros_neumann(Q, N)
    m_contr = menor_m_contracao(Q)
    grade = []
    for K in K_GRADE:
        S_c, _ = cbind.neumann_partial(Q, K)
        S_np = ref.neumann_parcial(Q, K)
        grade.append({"K": K, "erro_C": float(np.abs(N - S_c).sum(axis=1).max()),
                      "erro_numpy_incremental": float(neu.loc[neu["K"] == K, "erro_inf"].iloc[0]),
                      "dif_S_C_numpy_termo_a_termo": float(np.abs(S_c - S_np).max())})
    grade = pd.DataFrame(grade)
    abaixo = neu.loc[neu["erro_inf"] < 1e-10, "K"]
    excesso = float((neu["erro_inf"] - neu["cota"]).max())

    verif = [
        v("(a) t: C (N·1) × numpy (solve com I − Q)", nome, "C mk_absorption_time", "numpy solve",
          e2._texto_vetor(a_c["t"]), e2._texto_vetor(a_np["t"]), TOL_CAMINHOS,
          discrepancia=float(np.abs(a_c["t"] - a_np["t"]).max())),
        v("(a) t: C × série Σ Pr(T > k) (relativa)", nome, "C mk_absorption_time", f"série ({termos} termos)",
          e2._texto_vetor(a_c["t"]), e2._texto_vetor(t_s), TOL_CAMINHOS,
          discrepancia=float(np.abs(a_c["t"] - t_s).max() / np.abs(t_s).max())),
        v("(a) t_i = m_i4 da Etapa 5 (sistemas de primeira passagem)", nome, "C mk_absorption_time",
          "C mk_first_passage", e2._texto_vetor(a_c["t"]), e2._texto_vetor(M[:3, 3]), TOL_CAMINHOS,
          discrepancia=float(np.abs(a_c["t"] - M[:3, 3]).max())),
        v("(a) Var: C × numpy (relativa)", nome, "C mk_absorption_time", "numpy",
          e2._texto_vetor(a_c["var"]), e2._texto_vetor(a_np["var"]), TOL_CAMINHOS,
          discrepancia=float(np.abs(a_c["var"] - a_np["var"]).max() / np.abs(a_np["var"]).max())),
        v("(a) Var: C × série Σ (2k + 1) Pr(T > k) (relativa)", nome, "C mk_absorption_time", "série",
          e2._texto_vetor(a_c["var"]), e2._texto_vetor(var_s), TOL_CAMINHOS,
          discrepancia=float(np.abs(a_c["var"] - var_s).max() / np.abs(var_s).max())),
        v("(a) N: C (mk_fundamental) × numpy.linalg.inv", nome, "C mk_fundamental", "numpy inv",
          float(np.abs(a_c["N"]).max()), float(np.abs(a_np["N"]).max()), TOL_CAMINHOS,
          discrepancia=float(np.abs(a_c["N"] - a_np["N"]).max())),
        v("(a) Pr(T > 52): C (mk_matpow) × numpy (matrix_power)", nome, "C mk_matpow", "numpy matrix_power",
          e2._texto_vetor(s52_c), e2._texto_vetor(s52_np), TOL_CAMINHOS,
          discrepancia=float(np.abs(s52_c - s52_np).max())),
        v("(a) absorção certa com o nível 4 absorvente: B1 = 1", nome, "C N·R", "1",
          e2._texto_vetor(a_c["B"].ravel()), "1; 1; 1", TOL_IDENTIDADE,
          discrepancia=float(np.abs(a_c["B"].sum(axis=1) - 1.0).max())),
        v("(b) B: C (N·R) × numpy (solve (I − Q)B = R)", nome, "C mk_absorption_prob", "numpy solve",
          e2._texto_vetor(b_c["B"].ravel()), e2._texto_vetor(b_np["B"].ravel()), TOL_CAMINHOS,
          discrepancia=float(np.abs(b_c["B"] - b_np["B"]).max())),
        v("(b) B1 = 1", nome, "C B·1", "1", e2._texto_vetor(b_c["B"].sum(axis=1)), "1; 1", TOL_IDENTIDADE,
          discrepancia=float(np.abs(b_c["B"].sum(axis=1) - 1.0).max())),
        v("(c) episódios (em 1 + em 4 + censurados) = transições 1 → 2 em C (Etapa 2)", nome, "episódios",
          "C[1, 2]", int(len(ep)), int(C[0, 1])),
        v("(c) transições 1 → 2 nos trechos = C[1, 2] (Etapa 2)", nome, "trechos", "C[1, 2]",
          entradas_12, int(C[0, 1])),
        v("(c) episódios completos por ano somam o total", nome, "e6_episodios_por_ano", "e6_episodios_resumo",
          int(por_ano["episodios"].sum()) if len(por_ano) else resumo_ep["episodios"], resumo_ep["episodios"]),
        v("(c) IC de Clopper–Pearson: scipy binomtest × quantis da beta", nome, "scipy binomtest (exact)",
          "scipy beta.ppf", f"{resumo_ep['ic95_clopper_pearson_inf']:.12g}; {resumo_ep['ic95_clopper_pearson_sup']:.12g}",
          f"{cp_beta[0]:.12g}; {cp_beta[1]:.12g}", TOL_IC,
          discrepancia=float(max(abs(resumo_ep["ic95_clopper_pearson_inf"] - cp_beta[0]),
                                 abs(resumo_ep["ic95_clopper_pearson_sup"] - cp_beta[1])))
          if resumo_ep["episodios"] else 0.0),
        v(f"(d) ||N − S_K||_∞ <= ||Q^(K+1)||_∞ ||N||_∞, K = 0..{K_MAX} (maior excesso)", nome, "erro", "cota",
          excesso, 0.0, TOL_NEUMANN, discrepancia=max(0.0, excesso)),
        v("(d) ||N − S_K||_∞: C (mk_neumann_partial) × numpy incremental, K da grade", nome, "C", "numpy",
          e2._texto_vetor(grade["erro_C"]), e2._texto_vetor(grade["erro_numpy_incremental"]), TOL_NEUMANN,
          discrepancia=float(np.abs(grade["erro_C"] - grade["erro_numpy_incremental"]).max())),
        v("(d) S_K: C × numpy termo a termo (markov.neumann_parcial), K da grade", nome, "C",
          "numpy matrix_power", float(grade["dif_S_C_numpy_termo_a_termo"].max()), 0.0, TOL_NEUMANN),
        v(f"(d) S_K → N: ||N − S_{K_MAX}||_∞ < 1e-10", nome, "C mk_neumann_partial", "N",
          float(grade["erro_C"].iloc[-1]), 0.0, 1e-10),
        v("(d) hipótese da Proposição 4: existe m <= 100 com ||Q^m||_∞ < 1", nome, "C ||Q^m||_∞", "1",
          m_contr if m_contr is not None else "nenhum", "existe", 0.0,
          discrepancia=0.0 if m_contr is not None else 1.0),
    ]
    resumo = {"matriz": nome, "rho_Q": float(np.max(np.abs(np.linalg.eigvals(Q)))),
              "norma_Q_inf": float(np.abs(Q).sum(axis=1).max()), "menor_m_norma_Qm_menor_1": m_contr,
              "norma_Qm_inf": cbind.neumann_partial(Q, m_contr)[1] if m_contr is not None else np.nan,
              "norma_N_inf": float(np.abs(N).sum(axis=1).max()),
              "K_erro_menor_1e-6": int(neu.loc[neu["erro_inf"] < 1e-6, "K"].min()),
              "K_erro_menor_1e-10": int(abaixo.min()) if abaixo.size else None,
              "erro_minimo": float(neu["erro_inf"].min()), "termos_serie_momentos": termos,
              "rho_Q_23": float(np.max(np.abs(np.linalg.eigvals(b_c["Q"]))))}
    tabela_neu = neu[(neu["K"] <= K_TABELA) | (neu["K"] % 10 == 0)].assign(matriz=nome)
    return {"tempo": tempo, "N": pd.DataFrame(linhas_N), "B": pd.DataFrame(linhas_B), "episodios": ep,
            "por_ano": por_ano, "resumo_ep": resumo_ep, "neumann": tabela_neu, "grade": grade.assign(matriz=nome), "resumo": resumo,
            "verificacoes": verif}


def verificar_tabela1() -> list[dict[str, object]]:
    """t, Var e B da Tabela 1 (P_ref fictícia), pelos caminhos C, numpy e série; B1 = 1."""
    v = comum.linha_verificacao
    linhas = []
    for caminho, f in (("C", cbind.absorbing_chain), ("numpy", ref.cadeia_absorvente)):
        a = f(e3.P_REF, ABS_VERMELHO)
        b = f(e3.P_REF, ABS_VERDE_VERMELHO)
        linhas += [
            v(f"Tabela 1: t com o nível 4 absorvente ({caminho})", "pref", caminho, "Tabela 1",
              e2._texto_vetor(a["t"]), e2._texto_vetor(T_TABELA1), TOL_TABELA1,
              discrepancia=float(np.abs(a["t"] - T_TABELA1).max())),
            v(f"Tabela 1: Var do tempo até o vermelho ({caminho})", "pref", caminho, "Tabela 1",
              e2._texto_vetor(a["var"]), e2._texto_vetor(VAR_TABELA1), TOL_TABELA1,
              discrepancia=float(np.abs(a["var"] - VAR_TABELA1).max())),
            v(f"Tabela 1: B com transientes {{2, 3}} ({caminho})", "pref", caminho, "Tabela 1",
              e2._texto_vetor(b["B"].ravel()), e2._texto_vetor(B_TABELA1.ravel()), TOL_TABELA1,
              discrepancia=float(np.abs(b["B"] - B_TABELA1).max())),
        ]
    t_s, var_s, _ = momentos_por_serie(cbind.absorbing_split(e3.P_REF, ABS_VERMELHO)[0])
    b = cbind.absorbing_chain(e3.P_REF, ABS_VERDE_VERMELHO)["B"]
    linhas += [
        v("Tabela 1: t pela série Σ Pr(T > k)", "pref", "série", "Tabela 1", e2._texto_vetor(t_s),
          e2._texto_vetor(T_TABELA1), TOL_TABELA1, discrepancia=float(np.abs(t_s - T_TABELA1).max())),
        v("Tabela 1: Var pela série Σ (2k + 1) Pr(T > k)", "pref", "série", "Tabela 1", e2._texto_vetor(var_s),
          e2._texto_vetor(VAR_TABELA1), TOL_TABELA1, discrepancia=float(np.abs(var_s - VAR_TABELA1).max())),
        v("Tabela 1: B1 = 1", "pref", "C", "1", e2._texto_vetor(b.sum(axis=1)), "1; 1", TOL_IDENTIDADE,
          discrepancia=float(np.abs(b.sum(axis=1) - 1.0).max())),
    ]
    return linhas


# ------------------------------------------------------------ figuras

def figura_episodios(resumos: pd.DataFrame, base: Path) -> list[Path]:
    """Proporção de episódios terminados em 4, com IC de 95% (Clopper–Pearson e bootstrap por anos), × b_24."""
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(3.4, 2.4), constrained_layout=True)
        x = np.arange(len(resumos))
        prop = resumos["proporcao_4"].to_numpy()
        erro = np.vstack([prop - resumos["ic95_clopper_pearson_inf"].to_numpy(),
                          resumos["ic95_clopper_pearson_sup"].to_numpy() - prop])
        ax.vlines(x - 0.1, resumos["ic95_bootstrap_anos_inf"], resumos["ic95_bootstrap_anos_sup"], color="0.75",
                  linewidth=5, zorder=1, label="IC 95% bootstrap por anos")
        ax.errorbar(x - 0.1, prop, yerr=erro, fmt="o", color="black", markerfacecolor="white", markersize=5,
                    capsize=3, linewidth=0.8, zorder=3, label="dados: proporção e IC 95% (Clopper–Pearson)")
        ax.plot(x + 0.1, resumos["b_24_modelo"], linestyle="none", marker="s", color="black", markersize=5,
                zorder=3, label=r"modelo: $b_{24}$ (cadeia absorvente)")
        ax.set_xticks(x, [f"{NOMES[m]}\n{n} episódios" for m, n in zip(resumos["matriz"], resumos["episodios"])])
        ax.set_xlim(-0.5, len(resumos) - 0.5)
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(formatador_virgula(1))
        ax.set_ylabel("Pr(vermelho antes do verde)")
        ax.legend(frameon=False, fontsize=6, loc="upper right")
        return salvar_figura(fig, base)


def figura_neumann(neumann: pd.DataFrame, resumos: Mapping[str, Mapping[str, object]], base: Path) -> list[Path]:
    """||N − S_K||_∞ (escala log) e a cota ||Q^{K+1}||_∞ ||N||_∞, um painel por matriz."""
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(1, len(MATRIZES), figsize=(6.3, 2.4), sharey=True, constrained_layout=True)
        for ax, nome in zip(eixos, MATRIZES):
            s = neumann[neumann["matriz"] == nome]
            ax.semilogy(s["K"], s["cota"], color="0.6", linewidth=1.8, linestyle="--",
                        label=r"cota $\|Q^{K+1}\|_\infty\,\|N\|_\infty$")
            ax.semilogy(s["K"], s["erro_inf"], color="black", linewidth=0.9, label=r"$\|N - S_K\|_\infty$")
            ax.axhline(1e-10, color="0.4", linewidth=0.6, linestyle=":", label=r"$10^{-10}$")
            r = resumos[nome]
            rho = f"{r['rho_Q']:.3f}".replace(".", ",")
            ax.set_title(f"{NOMES[nome]}\nρ(Q) = {rho}; " + r"$\|Q^m\|_\infty < 1$" + f" para m = {r['menor_m_norma_Qm_menor_1']}",
                         fontsize=7)
            ax.set_xlabel("K (termos da soma parcial)")
        eixos[0].set_ylabel("erro na norma infinito")
        fig.legend(*eixos[0].get_legend_handles_labels(), frameon=False, fontsize=6, ncol=3,
                   loc="outside lower center")
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.12g")
    return caminho


def trechos_com_se(series: Sequence[comum.Serie]) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Trechos de níveis (os de ``etapa5.trechos_niveis``), as SE de cada semana e o geocódigo de cada trecho."""
    niveis, ses, geos = [], [], []
    for s in series:
        d = s.dados[s.dados["nivel"] >= 1]
        o = d["ordinal"].to_numpy()
        if o.size == 0:
            continue
        cortes = np.flatnonzero(np.diff(o) != 1) + 1
        for nv, se in zip(np.split(d["nivel"].to_numpy(np.int64), cortes), np.split(d["SE"].to_numpy(np.int64), cortes)):
            niveis.append(nv)
            ses.append(se)
            geos.append(s.geocode)
    return niveis, ses, geos


def main(destino: Path = comum.DIR_RESULTS, manifesto: Path = comum.MANIFESTO,
         raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 6 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    series = comum.carregar_series(manifesto, raiz)
    cont = e2.contagens(series)
    grupos = {"serra": [series[comum.GEOCODE_SERRA]], "vitoria": [series[comum.GEOCODE_ESCOLHIDO]],
              "es": [series[g] for g in sorted(series)]}
    rng = np.random.default_rng(comum.SEMENTE)  # um gerador, usado na ordem Serra, escolhido, ES
    analises, consistencia = {}, []
    for nome in MATRIZES:
        niveis, ses, geos = trechos_com_se(grupos[nome])
        ref_e5 = [t for s in grupos[nome] for t in e5.trechos_niveis(s)]
        iguais = len(ref_e5) == len(niveis) and all(np.array_equal(x, y) for x, y in zip(ref_e5, niveis))
        consistencia.append(comum.linha_verificacao(
            "(c) trechos com SE idênticos aos trechos da Etapa 5", nome, "trechos_com_se",
            "etapa5.trechos_niveis", "sim" if iguais else "não", "sim"))
        analises[nome] = analisar(nome, cont[nome].C, niveis, ses, geos, rng)

    def juntar(chave: str) -> pd.DataFrame:
        return pd.concat([a[chave] for a in analises.values()], ignore_index=True)

    _csv(juntar("tempo"), tabelas / "e6_tempo_vermelho.csv")
    _csv(juntar("N"), tabelas / "e6_N.csv")
    _csv(juntar("B"), tabelas / "e6_B.csv")
    _csv(juntar("episodios"), tabelas / "e6_episodios.csv")
    resumos_ep = pd.DataFrame([a["resumo_ep"] for a in analises.values()])
    _csv(resumos_ep, tabelas / "e6_episodios_resumo.csv")
    _csv(juntar("por_ano")[["matriz", "ano", "episodios", "terminados_em_4", "proporcao_4"]],
         tabelas / "e6_episodios_por_ano.csv")
    neumann = juntar("neumann")
    _csv(neumann[["matriz", "K", "erro_inf", "norma_Q_K1", "cota"]], tabelas / "e6_neumann.csv")
    _csv(pd.DataFrame([a["resumo"] for a in analises.values()]), tabelas / "e6_resumo.csv")
    ver = pd.DataFrame([x for a in analises.values() for x in a["verificacoes"]] + consistencia + verificar_tabela1(),
                       columns=comum.COLUNAS_VERIFICACAO)
    _csv(ver, tabelas / "verificacao_e6.csv")
    figura_episodios(resumos_ep, figuras / "e6_episodios")
    figura_neumann(neumann, {n: a["resumo"] for n, a in analises.items()}, figuras / "e6_neumann")

    resumo = {"verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
              "b24_episodios": {n: (round(a["resumo_ep"]["b_24_modelo"], 3),
                                    f"{a['resumo_ep']['terminados_em_4']}/{a['resumo_ep']['episodios']}")
                                for n, a in analises.items()}}
    print(f"[etapa6] {resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas; "
          f"(b_24, episódios terminados em 4): {resumo['b24_episodios']}.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 6: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e6.csv)")
    return resumo


if __name__ == "__main__":
    main()
# [/IA]
