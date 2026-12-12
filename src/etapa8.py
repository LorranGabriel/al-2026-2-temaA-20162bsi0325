# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 8: sazonalidade (G², matriz anual), ordem (16 estados, BIC) e municípios
"""Etapa 8 — A dinâmica é a mesma em toda parte e em todo tempo?

Executada por ``run_all.py`` depois das Etapas 1–7 (lê ``e1_auditoria.csv``
para conferir a elegibilidade).

(a) Sazonalidade (ES agregado): P̂_A (transições que começam nas SE 1–26) e
    P̂_B (SE 27 em diante, inclusive SE 53); G² de homogeneidade (Eq. E8.1)
    com gl = Σ_i (c_i − 1) (Eq. E8.2), conferido por
    ``scipy.stats.chi2_contingency(lambda_="log-likelihood")`` linha a linha;
    matriz anual A = P̂_A^26 P̂_B^26 (Eq. E8.3), sua estacionária (distribuição
    na SE 1 do regime periódico), o perfil semanal da cadeia periódica e a
    comparação com π.
(b) Ordem: cadeia de 2ª ordem como cadeia de 1ª ordem em 16 estados
    (X_{t−1}, X_t) (Eq. E8.4), estimada pelas triplas de semanas consecutivas;
    log-verossimilhanças das ordens 1 e 2 nas mesmas triplas (Eq. E8.5), BIC
    (Eq. E8.6) com três contagens de parâmetros (decisão A40), razão de
    verossimilhança conferida por tabelas de contingência X_{t−1} × X_{t+1}
    dado X_t; estacionária de 16 estados e marginais. Serra (pedido) e ES
    agregado (complemento, A41).
(c) Municípios elegíveis (critério da Etapa 1): π_4, |λ2| e m14 por dois
    caminhos; IC de π_4 e do posto por bootstrap paramétrico (A42); figura
    π_4 × população (Censo 2022) e tabela dos dez maiores π_4.

Saídas: ``results/tabelas/e8_*.csv`` e ``verificacao_e8.csv``; figuras
``results/figuras/e8_sazonalidade.{pdf,png}`` e ``e8_pi4_populacao.{pdf,png}``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import xlogy
from matplotlib.ticker import FuncFormatter
from scipy.stats import chi2, chi2_contingency

if __package__ in (None, ""):  # execução como script: python src/etapa8.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import etapa1 as e1  # noqa: E402
from src import etapa2 as e2  # noqa: E402
from src import etapa3 as e3  # noqa: E402
from src import etapa4 as e4  # noqa: E402
from src import etapa5 as e5  # noqa: E402
from src import markov as ref  # noqa: E402
from src.graficos import ESTILO, formatador_virgula, milhar, plt, salvar_figura  # noqa: E402

N = len(comum.NIVEIS)
N2 = N * N
NOMES = e2.NOMES
SE_FIM_A = 26                 # estação A: transições que começam nas SE 1–26
PASSOS = 26                   # A = P̂_A^26 P̂_B^26 (enunciado)
SEMANAS_ANO = 2 * PASSOS
NIVEL_ALTO = 4
CONFIANCA = 0.95
N_BOOT = 500                  # réplicas do bootstrap paramétrico por município (A42)
TOP = 10
TOL_CAMINHOS = 1e-10          # C × numpy (A, π, π16, m14)
TOL_G2 = 1e-9                 # G² fórmula × scipy (relativa)
TOL_IDENTIDADE = 1e-12        # linhas estocásticas, marginais, periodicidade
TOL_ESPECTRO = e4.TOL_CAMINHOS
TOL_TABELA1 = e3.TOL_TABELA1


# ------------------------------------------------------------ utilidades

def _arrays(serie: comum.Serie) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = serie.dados
    return d["ordinal"].to_numpy(np.int64), d["nivel"].to_numpy(np.int64), d["SE"].to_numpy(np.int64)


def _pares_validos(o: np.ndarray, nv: np.ndarray) -> np.ndarray:
    """Índices t das transições válidas (t, t + 1): semanas consecutivas, ambas com nível."""
    return np.flatnonzero((np.diff(o) == 1) & (nv[:-1] >= 1) & (nv[1:] >= 1))


def normalizar(C: np.ndarray) -> np.ndarray:
    """P = C com linhas divididas pela soma (numpy; linhas sem contagem viram NaN)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return C / C.sum(axis=1, keepdims=True)


def _texto(x: Sequence[float]) -> str:
    return e2._texto_vetor(np.asarray(x, dtype=np.float64).ravel())


# ------------------------------------------------------------ (a) sazonalidade

def contagens_estacao(series: Sequence[comum.Serie]) -> dict[str, np.ndarray]:
    """C_A e C_B por pares (numpy): estação A se a semana de origem tem SE 1–26, B caso contrário."""
    saida = {"A": np.zeros((N, N)), "B": np.zeros((N, N))}
    for s in series:
        o, nv, se = _arrays(s)
        k = _pares_validos(o, nv)
        a = (se[k] % 100) <= SE_FIM_A
        for est, m in (("A", a), ("B", ~a)):
            np.add.at(saida[est], (nv[k[m]] - 1, nv[k[m] + 1] - 1), 1.0)
    return saida


def contagens_estacao_C(series: Sequence[comum.Serie]) -> dict[str, np.ndarray]:
    """C_A e C_B por ``mk_count_transitions`` (segundo caminho).

    Cada par candidato (t, t + 1) da estação vira um segmento de 2 semanas com
    ordinais (10m, 10m + Δ), Δ = diferença real de ordinal (no máximo 5); o C
    confere sozinho se as semanas são consecutivas e se têm nível, e os
    segmentos ficam separados por lacunas.
    """
    saida = {"A": np.zeros((N, N)), "B": np.zeros((N, N))}
    for s in series:
        o, nv, se = _arrays(s)
        t = np.arange(o.size - 1)
        a = (se[t] % 100) <= SE_FIM_A
        for est, m in (("A", a), ("B", ~a)):
            tt = t[m]
            if tt.size == 0:
                continue
            nivel = np.column_stack([nv[tt], nv[tt + 1]]).ravel()
            base = 10 * np.arange(tt.size)
            ordem = np.column_stack([base, base + np.minimum(o[tt + 1] - o[tt], 5)]).ravel()
            saida[est] += cbind.count_transitions(nivel, ordem)[0]
    return saida


def g2_homogeneidade(grupos: Sequence[np.ndarray]) -> tuple[float, int, np.ndarray]:
    """G² = 2 Σ_s Σ_ij n^s_ij ln(p̂^s_ij / p̂_ij) e gl = (S − 1) Σ_i (c_i − 1) (Eqs. E8.1–E8.2).

    p̂ da matriz agregada Σ_s C^s; c_i = nº de entradas positivas da linha i da
    agregada; termos com n^s_ij = 0 valem 0. Com S = 2, gl = Σ_i (c_i − 1).

    Returns:
        (G², gl, c_i por linha).
    """
    agregada = np.sum(grupos, axis=0)
    P = normalizar(agregada)
    g2 = 0.0
    for C in grupos:
        Ps = normalizar(C)
        m = C > 0
        g2 += 2.0 * float((C[m] * np.log(Ps[m] / P[m])).sum())
    c = (agregada > 0).sum(axis=1)
    return g2, int((len(grupos) - 1) * (c - 1)[agregada.sum(axis=1) > 0].sum()), c


def g2_contingencia(tabelas: Sequence[np.ndarray]) -> tuple[float, int]:
    """Soma de G² e de gl de tabelas de contingência por ``scipy.stats.chi2_contingency`` (segundo caminho).

    Linhas e colunas vazias saem da tabela (zeros amostrais nas margens não
    dão graus de liberdade); tabelas com menos de 2 linhas ou 2 colunas
    contribuem com 0. ``correction=False`` evita a correção de Yates quando gl = 1.
    """
    g2, gl = 0.0, 0
    for T in tabelas:
        T = np.asarray(T, dtype=np.float64)
        T = T[T.sum(axis=1) > 0][:, T.sum(axis=0) > 0]
        if T.shape[0] >= 2 and T.shape[1] >= 2:
            r = chi2_contingency(T, correction=False, lambda_="log-likelihood")
            g2 += float(r.statistic)
            gl += int(r.dof)
    return g2, gl


def perfil_periodico(PA: np.ndarray, PB: np.ndarray, mu1: np.ndarray) -> np.ndarray:
    """Distribuição μ_w nas SE w = 1..53 do regime periódico: μ_{w+1} = μ_w P̂_A (w <= 26) ou μ_w P̂_B.

    Com μ_1 = estacionária de A = P̂_A^26 P̂_B^26, vale μ_53 = μ_1.
    """
    mu = np.empty((SEMANAS_ANO + 1, N))
    mu[0] = mu1
    for w in range(1, SEMANAS_ANO + 1):
        mu[w] = mu[w - 1] @ (PA if w <= PASSOS else PB)
    return mu


def perfil_observado(series: Sequence[comum.Serie]) -> np.ndarray:
    """Fração das semanas-município em cada nível por SE do ano (1..52), entre as semanas com nível."""
    cont = np.zeros((SEMANAS_ANO, N))
    for s in series:
        _, nv, se = _arrays(s)
        w = se % 100
        m = (nv >= 1) & (w <= SEMANAS_ANO)
        np.add.at(cont, (w[m] - 1, nv[m] - 1), 1.0)
    return normalizar(cont)


def analisar_sazonalidade(series: Sequence[comum.Serie], C_es: np.ndarray) -> dict[str, object]:
    """(a) para o ES agregado."""
    v = comum.linha_verificacao
    C = contagens_estacao(series)
    C_c = contagens_estacao_C(series)
    g2, gl, c = g2_homogeneidade([C["A"], C["B"]])
    g2_sp, gl_sp = g2_contingencia([np.vstack([C["A"][i], C["B"][i]]) for i in range(N)])
    q95 = float(chi2.ppf(CONFIANCA, gl))
    PA, PB = cbind.estimate_P(C["A"], 0.0), cbind.estimate_P(C["B"], 0.0)
    P = cbind.estimate_P(C["A"] + C["B"], 0.0)
    A = cbind.matmul(cbind.matpow(PA, PASSOS)[0], cbind.matpow(PB, PASSOS)[0])
    A_np = np.linalg.matrix_power(normalizar(C["A"]), PASSOS) @ np.linalg.matrix_power(normalizar(C["B"]), PASSOS)
    BA = cbind.matmul(cbind.matpow(PB, PASSOS)[0], cbind.matpow(PA, PASSOS)[0])
    pi = cbind.stationary_solve(P)
    pi_A = cbind.stationary_solve(A)
    pi_A_np = ref.estacionaria_autovetor(A_np)
    pi_27 = cbind.stationary_solve(BA)
    mu = perfil_periodico(PA, PB, pi_A)
    media = mu[:SEMANAS_ANO].mean(axis=0)
    obs = perfil_observado(series)
    ocupacao = (C["A"] + C["B"]).sum(axis=1) / (C["A"] + C["B"]).sum()
    ok, desvio, minimo = cbind.check_stochastic(A)

    matrizes = pd.DataFrame([{"estacao": est, "de": i + 1, "para": j + 1, "C": int(M[i, j]), "P": Pm[i, j]}
                             for est, M, Pm in (("A (SE 1–26)", C["A"], PA), ("B (SE 27–53)", C["B"], PB),
                                                ("agregada", C["A"] + C["B"], P))
                             for i in range(N) for j in range(N)])
    teste = pd.DataFrame([{"G2": g2, "gl": gl, "quantil_0_95": q95, "p_valor": float(chi2.sf(g2, gl)),
                           "homogeneidade_rejeitada": bool(g2 > q95), "G2_scipy": g2_sp, "gl_scipy": gl_sp,
                           "c_i": _texto(c), "transicoes_A": int(C["A"].sum()), "transicoes_B": int(C["B"].sum())}])
    anual = pd.DataFrame([{"de": i + 1, "para": j + 1, "A": A[i, j]} for i in range(N) for j in range(N)])
    dist = []
    for rotulo, x in (("π homogênea (P̂ agregada)", pi), ("μ_1: estacionária de A (início da SE 1)", pi_A),
                      ("μ_27: estacionária de P̂_B^26 P̂_A^26 (início da SE 27)", pi_27),
                      ("média anual do regime periódico (SE 1–52)", media),
                      ("ocupação observada (origens das transições)", ocupacao)):
        dist.append({"distribuicao": rotulo, **{f"p{k + 1}": x[k] for k in range(N)},
                     "dist1_a_pi": float(np.abs(x - pi).sum())})
    perfil = pd.DataFrame({"SE": np.arange(1, SEMANAS_ANO + 1),
                           **{f"modelo_p{k + 1}": mu[:SEMANAS_ANO, k] for k in range(N)},
                           **{f"observado_p{k + 1}": obs[:, k] for k in range(N)}})

    verif = [
        v("(a) C_A + C_B = C do ES (Etapa 2)", "es", "estações", "etapa2.contagens", int((C["A"] + C["B"]).sum()),
          int(C_es.sum()), 0.0, discrepancia=float(np.abs(C["A"] + C["B"] - C_es).max())),
        v("(a) C_A e C_B: numpy (pares) × C (mk_count_transitions em segmentos)", "es", "numpy", "C",
          _texto([C["A"].sum(), C["B"].sum()]), _texto([C_c["A"].sum(), C_c["B"].sum()]), 0.0,
          discrepancia=max(float(np.abs(C["A"] - C_c["A"]).max()), float(np.abs(C["B"] - C_c["B"]).max()))),
        v("(a) G²: fórmula (E8.1) × scipy chi2_contingency(lambda_='log-likelihood') por linha (relativa)", "es",
          "fórmula", "scipy", g2, g2_sp, TOL_G2, discrepancia=abs(g2 - g2_sp) / max(1.0, abs(g2))),
        v("(a) gl: Σ_i (c_i − 1) × soma dos gl das tabelas 2 × c_i", "es", "fórmula", "scipy", gl, gl_sp, 0.0),
        v("(a) A = P̂_A^26 P̂_B^26: C (mk_matpow, mk_matmul) × numpy (matrix_power)", "es", "C", "numpy",
          float(np.abs(A).max()), float(np.abs(A_np).max()), TOL_CAMINHOS, discrepancia=float(np.abs(A - A_np).max())),
        v("(a) A estocástica (mk_check_stochastic)", "es", "C", "1", desvio, 0.0, TOL_IDENTIDADE,
          discrepancia=desvio if ok else 1.0),
        v("(a) estacionária de A: C (mk_stationary_solve) × numpy (autovetor)", "es", "C", "numpy", _texto(pi_A),
          _texto(pi_A_np), TOL_CAMINHOS, discrepancia=float(np.abs(pi_A - pi_A_np).max())),
        v("(a) regime periódico: μ_53 = μ_1", "es", "μ_1 P̂_A^26 P̂_B^26", "μ_1", _texto(mu[-1]), _texto(mu[0]),
          TOL_IDENTIDADE, discrepancia=float(np.abs(mu[-1] - mu[0]).sum())),
        v("(a) μ_27 do perfil × estacionária de P̂_B^26 P̂_A^26 (C)", "es", "perfil", "C", _texto(mu[PASSOS]),
          _texto(pi_27), TOL_CAMINHOS, discrepancia=float(np.abs(mu[PASSOS] - pi_27).max())),
    ]
    return {"matrizes": matrizes, "teste": teste, "anual": anual, "distribuicoes": pd.DataFrame(dist),
            "perfil": perfil, "pi": pi, "verificacoes": verif}


# ------------------------------------------------------------ (b) ordem

def triplas(series: Sequence[comum.Serie]) -> np.ndarray:
    """n_ijk = nº de triplas (X_{t−1}, X_t, X_{t+1}) = (i, j, k) em 3 semanas consecutivas com nível (numpy)."""
    n3 = np.zeros((N, N, N))
    for s in series:
        o, nv, _ = _arrays(s)
        if o.size < 3:
            continue
        k = np.flatnonzero((np.diff(o)[:-1] == 1) & (np.diff(o)[1:] == 1)
                           & (nv[:-2] >= 1) & (nv[1:-1] >= 1) & (nv[2:] >= 1))
        np.add.at(n3, (nv[k] - 1, nv[k + 1] - 1, nv[k + 2] - 1), 1.0)
    return n3


def serie_pares(serie: comum.Serie) -> tuple[np.ndarray, np.ndarray]:
    """Série codificada no estado ampliado: s_t = 4(X_{t−1} − 1) + X_t (1..16), 0 se o par não é válido."""
    o, nv, _ = _arrays(serie)
    s = np.zeros(o.size, dtype=np.int64)
    if o.size > 1:
        ok = (np.diff(o) == 1) & (nv[:-1] >= 1) & (nv[1:] >= 1)
        s[1:][ok] = N * (nv[:-1][ok] - 1) + nv[1:][ok]
    return s, o


def contagens16_C(series: Sequence[comum.Serie]) -> np.ndarray:
    """Contagens 16×16 por ``mk_count_transitions`` com n = 16 na série de pares (segundo caminho)."""
    C16 = np.zeros((N2, N2))
    for serie in series:
        s, o = serie_pares(serie)
        C16 += cbind.count_transitions(s, o, n=N2)[0]
    return C16


def ampliar(n3: np.ndarray) -> np.ndarray:
    """Contagens 16×16 a partir de n_ijk: C16[(i, j), (j, k)] = n_ijk, zero fora da estrutura."""
    C16 = np.zeros((N2, N2))
    for i in range(N):
        for j in range(N):
            C16[N * i + j, N * j:N * j + N] = n3[i, j]
    return C16


def matriz16(n3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P de 2ª ordem em 16 estados (Eq. E8.4), numpy; linha sem dados recebe a linha de 1ª ordem (A39).

    P[(i, j), (j, k)] = n_ijk / n_ij·; se n_ij· = 0, P[(i, j), (j, k)] = p̂_jk
    de 1ª ordem estimada nas mesmas triplas (n_·jk / n_·j·).

    Returns:
        (P 16×16, máscara das linhas sem dados).
    """
    n1 = n3.sum(axis=0)
    p1 = normalizar(n1)
    P = np.zeros((N2, N2))
    vazias = np.zeros(N2, dtype=bool)
    for i in range(N):
        for j in range(N):
            tot = n3[i, j].sum()
            vazias[N * i + j] = tot == 0
            P[N * i + j, N * j:N * j + N] = n3[i, j] / tot if tot > 0 else p1[j]
    return P, vazias


def matriz16_C(n3: np.ndarray) -> np.ndarray:
    """Mesma matriz por ``mk_estimate_P`` (α = 0) nas contagens 16×16 com as linhas vazias preenchidas por n_·jk."""
    C16 = ampliar(n3)
    n1 = n3.sum(axis=0)
    for i in range(N):
        for j in range(N):
            if C16[N * i + j].sum() == 0:
                C16[N * i + j, N * j:N * j + N] = n1[j]
    return cbind.estimate_P(C16, 0.0)


def loglik(n3: np.ndarray) -> tuple[float, float]:
    """ℓ1 e ℓ2 nas mesmas triplas (Eq. E8.5): Σ n_ijk ln(n_·jk/n_·j·) e Σ n_ijk ln(n_ijk/n_ij·)."""
    n1 = n3.sum(axis=0)
    p1 = normalizar(n1)
    m = n3 > 0
    l1 = float((n3 * np.log(np.where(m, p1[None, :, :], 1.0))).sum())
    nij = n3.sum(axis=2, keepdims=True)
    l2 = float((n3[m] * np.log(n3[m] / np.broadcast_to(nij, n3.shape)[m])).sum())
    return l1, l2


def loglik_entropia(contagens: np.ndarray) -> float:
    """ℓ = Σ_linhas [Σ_k n_k ln n_k − n ln n] (``scipy.special.xlogy``; segundo caminho)."""
    c = contagens.reshape(-1, contagens.shape[-1])
    return float(xlogy(c, c).sum() - xlogy(c.sum(axis=1), c.sum(axis=1)).sum())


def parametros(n3: np.ndarray) -> dict[str, tuple[int, int]]:
    """(k1, k2) em três convenções (A40).

    * ``suporte_agregado`` (principal): c_j = entradas positivas da linha j de
      1ª ordem; r_j = nº de estados anteriores i com dados; k1 = Σ_j (c_j − 1),
      k2 = Σ_j r_j (c_j − 1). É a regra do gl de (a): k2 − k1 = Σ_j (r_j − 1)(c_j − 1).
    * ``celulas_positivas``: k = Σ_linhas (entradas positivas − 1) em cada matriz.
    * ``completa``: k1 = 4·3 = 12 e k2 = 16·3 = 48.
    """
    n1 = n3.sum(axis=0)
    c = (n1 > 0).sum(axis=1)
    r = (n3.sum(axis=2) > 0).sum(axis=0)
    k1 = int((c - 1)[n1.sum(axis=1) > 0].sum())
    k2 = int((r * (c - 1)).sum())
    nij = n3.sum(axis=2)
    k2_pos = int(sum((n3[i, j] > 0).sum() - 1 for i in range(N) for j in range(N) if nij[i, j] > 0))
    return {"suporte_agregado": (k1, k2), "celulas_positivas": (k1, k2_pos), "completa": (N * (N - 1), N2 * (N - 1))}


def analisar_ordem(nome: str, series: Sequence[comum.Serie], pi1: np.ndarray) -> dict[str, object]:
    """(b) para um conjunto de séries (Serra ou ES agregado); ``pi1`` = π de 1ª ordem (todas as transições)."""
    v = comum.linha_verificacao
    n3 = triplas(series)
    C16 = contagens16_C(series)
    P16, vazias = matriz16(n3)
    P16_c = matriz16_C(n3)
    ok, desvio, minimo = cbind.check_stochastic(P16_c)
    estrutura = np.ones((N2, N2), dtype=bool)
    for i in range(N):
        for j in range(N):
            estrutura[N * i + j, N * j:N * j + N] = False
    pi16 = cbind.stationary_solve(P16_c)
    pi16_np = ref.estacionaria_autovetor(P16)
    marg_t = pi16.reshape(N, N).sum(axis=0)      # Σ_i π(i, j): marginal em X_t
    marg_ant = pi16.reshape(N, N).sum(axis=1)    # Σ_j π(i, j): marginal em X_{t−1}
    p1 = normalizar(n3.sum(axis=0))
    l1, l2 = loglik(n3)
    l1_e, l2_e = loglik_entropia(n3.sum(axis=0)), loglik_entropia(n3)
    n = float(n3.sum())
    ks = parametros(n3)
    g2 = 2.0 * (l2 - l1)
    g2_sp, gl_sp = g2_contingencia([n3[:, j, :] for j in range(N)])
    k1, k2 = ks["suporte_agregado"]

    linhas = []
    for conv, (a, b) in ks.items():
        bic1, bic2 = -2 * l1 + a * np.log(n), -2 * l2 + b * np.log(n)
        linhas.append({"matriz": nome, "convencao_parametros": conv, "triplas": int(n), "loglik_ordem1": l1,
                       "loglik_ordem2": l2, "k1": a, "k2": b, "BIC_ordem1": bic1, "BIC_ordem2": bic2,
                       "ordem_preferida_BIC": 1 if bic1 <= bic2 else 2, "G2_razao_verossimilhanca": g2,
                       "gl": b - a, "p_valor": float(chi2.sf(g2, b - a)) if b > a else np.nan})
    tabela_P = pd.DataFrame([{"matriz": nome, "anterior": i + 1, "atual": j + 1, "seguinte": k + 1,
                              "n": int(n3[i, j, k]), "p_ordem2": P16[N * i + j, N * j + k],
                              "p_ordem1": p1[j, k], "linha_sem_dados": bool(vazias[N * i + j])}
                             for i in range(N) for j in range(N) for k in range(N)])
    tabela_pi = pd.DataFrame([{"matriz": nome, "anterior": i + 1, "atual": j + 1, "pi16": pi16[N * i + j],
                               "pi1_i_vezes_p1_ij": float(pi1[i] * p1[i, j])}
                              for i in range(N) for j in range(N)])
    marginais = pd.DataFrame({"matriz": nome, "nivel": np.arange(1, N + 1), "marginal_X_t": marg_t,
                              "marginal_X_t_menos_1": marg_ant, "pi_ordem1": pi1,
                              "diferenca_marginal_pi": marg_t - pi1})

    verif = [
        v("(b) contagens 16×16: C (mk_count_transitions, n = 16, série de pares) × numpy (triplas)", nome, "C",
          "numpy", int(C16.sum()), int(n3.sum()), 0.0, discrepancia=float(np.abs(C16 - ampliar(n3)).max())),
        v("(b) P 16×16: C (mk_estimate_P) × numpy", nome, "C", "numpy", float(np.abs(P16_c).max()),
          float(np.abs(P16).max()), TOL_IDENTIDADE, discrepancia=float(np.abs(P16_c - P16).max())),
        v("(b) cada linha da matriz de 16 estados é estocástica (mk_check_stochastic)", nome, "C", "1", desvio, 0.0,
          TOL_IDENTIDADE, discrepancia=desvio if ok and minimo >= 0 else 1.0),
        v("(b) estrutura (i, j) → (j, k): entradas (i, j) → (l, k) com l ≠ j são zero", nome, "P 16×16", "0",
          float(np.abs(P16_c[estrutura]).max()), 0.0, 0.0),
        v("(b) estacionária de 16 estados: C (mk_stationary_solve) × numpy (autovetor)", nome, "C", "numpy",
          float(pi16.max()), float(pi16_np.max()), TOL_CAMINHOS, discrepancia=float(np.abs(pi16 - pi16_np).max())),
        v("(b) resíduo ||π16 P − π16||_1", nome, "C", "0", float(np.abs(pi16 @ P16_c - pi16).sum()), 0.0,
          TOL_CAMINHOS),
        v("(b) marginal em X_t = marginal em X_{t−1} (estacionariedade)", nome, "Σ_i π(i, j)", "Σ_j π(j, k)",
          _texto(marg_t), _texto(marg_ant), TOL_IDENTIDADE, discrepancia=float(np.abs(marg_t - marg_ant).max())),
        v("(b) ℓ1 e ℓ2: Σ n ln p̂ × forma de entropia (xlogy)", nome, "Σ n ln p̂", "xlogy",
          _texto([l1, l2]), _texto([l1_e, l2_e]), TOL_CAMINHOS * max(1.0, abs(l1)),
          discrepancia=max(abs(l1 - l1_e), abs(l2 - l2_e))),
        v("(b) G² ordem 1 × 2 = 2(ℓ2 − ℓ1) × scipy (tabelas X_{t−1} × X_{t+1} dado X_t; relativa)", nome,
          "2(ℓ2 − ℓ1)", "scipy", g2, g2_sp, TOL_G2, discrepancia=abs(g2 - g2_sp) / max(1.0, abs(g2))),
        v("(b) gl: k2 − k1 (suporte agregado) × soma dos gl das tabelas de contingência", nome, "k2 − k1", "scipy",
          k2 - k1, gl_sp, 0.0),
    ]
    resumo = {"matriz": nome, "triplas": int(n), "pares_sem_dados": ", ".join(
        f"({i + 1},{j + 1})" for i in range(N) for j in range(N) if vazias[N * i + j]) or "nenhum",
        "pi16_em_pares_sem_dados": float(pi16[vazias].sum())}
    return {"ordem": pd.DataFrame(linhas), "P16": tabela_P, "pi16": tabela_pi, "marginais": marginais,
            "resumo": resumo, "verificacoes": verif}


# ------------------------------------------------------------ (c) municípios

def elegiveis(series: Mapping[int, comum.Serie]) -> list[int]:
    """Geocódigos elegíveis pelo critério da Etapa 1: >= 5 semanas em cada nível e >= 400 transições válidas."""
    saida = []
    for g in sorted(series):
        o, nv, _ = _arrays(series[g])
        por_nivel = [int(np.count_nonzero(nv == k)) for k in comum.NIVEIS]
        if min(por_nivel) >= e1.MIN_SEMANAS_NIVEL and cbind.count_transitions(nv, o)[1] >= e1.MIN_TRANSICOES:
            saida.append(g)
    return saida


def bootstrap_pi4(P: np.ndarray, trechos: Sequence[np.ndarray], rng: np.random.Generator,
                  n_sim: int = N_BOOT) -> np.ndarray:
    """π_4 em ``n_sim`` séries simuladas de P (mesma estrutura de trechos, ``etapa5.simular_trechos``), A42.

    Cada réplica é reestimada por máxima verossimilhança (α = 0); réplica com
    linha sem transições (P̂ indefinida) dá NaN.
    """
    replicas = e5.simular_trechos(P, trechos, n_sim, rng)
    Cb = np.zeros((n_sim, N, N))
    r = np.arange(n_sim)
    for k in range(len(trechos)):
        X = np.stack([rep[k] for rep in replicas]).astype(np.int64) - 1
        if X.shape[1] < 2:
            continue
        np.add.at(Cb, (np.repeat(r, X.shape[1] - 1), X[:, :-1].ravel(), X[:, 1:].ravel()), 1.0)
    linhas = Cb.sum(axis=2)
    validas = (linhas > 0).all(axis=1)
    pi4 = np.full(n_sim, np.nan)
    if validas.any():
        Pb = Cb[validas] / linhas[validas][:, :, None]
        M = np.swapaxes(Pb, 1, 2) - np.eye(N)
        M[:, -1, :] = 1.0
        rhs = np.zeros((M.shape[0], N, 1))
        rhs[:, -1, 0] = 1.0
        pi4[validas] = np.linalg.solve(M, rhs)[:, NIVEL_ALTO - 1, 0]
    return pi4


def postos(valores: np.ndarray) -> np.ndarray:
    """Posto 1 = maior, por linha (réplica); NaN não recebe posto e não conta para os demais."""
    maior = (valores[:, None, :] > valores[:, :, None]).sum(axis=2)
    return np.where(np.isnan(valores), np.nan, 1.0 + maior)


def analisar_municipios(series: Mapping[int, comum.Serie], destino: Path,
                        rng: np.random.Generator) -> dict[str, object]:
    """(c): π_4, |λ2|, m14 dos elegíveis, bootstrap de π_4 e do posto, tabela dos dez maiores."""
    v = comum.linha_verificacao
    geos = elegiveis(series)
    caminho = destino / "e1_auditoria.csv"
    if not caminho.is_file():
        raise FileNotFoundError(f"{caminho} não existe: execute a Etapa 1 antes (python run_all.py)")
    aud = pd.read_csv(caminho)
    geos_e1 = sorted(aud.loc[aud["elegivel"] == "sim", "geocode"].astype(int))
    pop = comum.populacao_censo2022()
    linhas, boot, d_pi, d_lam, d_m = [], [], 0.0, 0.0, 0.0
    for g in geos:
        s = series[g]
        o, nv, _ = _arrays(s)
        C, n_val = cbind.count_transitions(nv, o)
        P = cbind.estimate_P(C, 0.0)
        pi = cbind.stationary_solve(P)
        pi_np = ref.estacionaria_autovetor(P)
        lam = ref.espectro(P)
        _, dl = e4.emparelhar(lam, np.roots(e4.faddeev_leverrier(P)[::-1]))
        M = cbind.first_passage(P)
        M_np = ref.primeira_passagem_Z(P)
        d_pi = max(d_pi, float(np.abs(pi - pi_np).max()))
        d_lam = max(d_lam, dl)
        d_m = max(d_m, float(np.abs(M[0, 3] - M_np[0, 3])))
        b = bootstrap_pi4(P, e5.trechos_niveis(s), rng)
        boot.append(b)
        linhas.append({"geocode": g, "municipio": s.municipio, "populacao_censo2022": pop.get(g, np.nan),
                       "transicoes": n_val, "transicoes_do_nivel_4": int(C[3].sum()),
                       "semanas_nivel_4": int(np.count_nonzero(nv == 4)), "zeros_em_C": int((C == 0).sum()),
                       "pi4": float(pi[3]), "modulo_lambda2": float(np.abs(lam[1])), "m14": float(M[0, 3]),
                       "pi4_ic95_inf": float(np.nanquantile(b, (1 - CONFIANCA) / 2)),
                       "pi4_ic95_sup": float(np.nanquantile(b, 1 - (1 - CONFIANCA) / 2)),
                       "replicas_invalidas": int(np.isnan(b).sum())})
    tab = pd.DataFrame(linhas)
    rk = postos(np.column_stack(boot))
    tab["posto_pi4"] = tab["pi4"].rank(ascending=False, method="min").astype(int)
    tab["posto_ic95_inf"] = np.nanquantile(rk, (1 - CONFIANCA) / 2, axis=0)
    tab["posto_ic95_sup"] = np.nanquantile(rk, 1 - (1 - CONFIANCA) / 2, axis=0)
    tab["prob_entre_10_maiores"] = np.nanmean(np.where(np.isnan(rk), np.nan, rk <= TOP), axis=0)
    tab = tab.sort_values(["posto_pi4", "geocode"], kind="mergesort").reset_index(drop=True)
    top = tab.head(TOP)[["posto_pi4", "geocode", "municipio", "populacao_censo2022", "transicoes",
                         "transicoes_do_nivel_4", "pi4", "pi4_ic95_inf", "pi4_ic95_sup", "posto_ic95_inf",
                         "posto_ic95_sup", "prob_entre_10_maiores"]]
    verif = [
        v("(c) elegíveis recalculados = elegíveis de e1_auditoria.csv", "municipios", "etapa8", "etapa1",
          len(geos), len(geos_e1), 0.0, discrepancia=0.0 if geos == geos_e1 else 1.0),
        v("(c) π: C (mk_stationary_solve) × numpy (autovetor), maior diferença", "municipios", "C", "numpy",
          d_pi, 0.0, TOL_CAMINHOS),
        v("(c) espectro: eigvals × raízes de Faddeev–LeVerrier, maior diferença", "municipios", "numpy",
          "Faddeev–LeVerrier", d_lam, 0.0, TOL_ESPECTRO),
        v("(c) m14: C (mk_first_passage) × numpy (matriz fundamental Z), maior diferença", "municipios", "C",
          "numpy", d_m, 0.0, TOL_CAMINHOS),
        v("(c) população do Censo 2022 disponível para todos os elegíveis", "municipios", "IBGE", "elegíveis",
          int(tab["populacao_censo2022"].notna().sum()), len(geos), 0.0),
    ]
    return {"municipios": tab, "top": top, "verificacoes": verif}


# ------------------------------------------------------------ Tabela 1

def verificar_tabela1() -> list[dict[str, object]]:
    """Cadeia de 1ª ordem vista em 16 estados e matriz anual homogênea, com P_ref.

    Se P[(i, j), (j, k)] = p_jk, a estacionária de 16 estados é π_i p_ij e a
    marginal em X_t é π (Tabela 1). Com P_A = P_B = P_ref, A = P^52 e a
    estacionária de A é π.
    """
    v = comum.linha_verificacao
    n3 = np.broadcast_to(e3.P_REF[None, :, :], (N, N, N)).copy()   # n_ijk ∝ p_jk: linhas de 2ª ordem = 1ª
    P16 = matriz16_C(n3)
    pi16 = cbind.stationary_solve(P16)
    esperado = (e3.PI_TABELA1[:, None] * e3.P_REF).ravel()
    A = cbind.matmul(cbind.matpow(e3.P_REF, PASSOS)[0], cbind.matpow(e3.P_REF, PASSOS)[0])
    piA = cbind.stationary_solve(A)
    return [
        v("Tabela 1: marginal em X_t da cadeia de 16 estados = π", "pref", "C", "Tabela 1",
          _texto(pi16.reshape(N, N).sum(axis=0)), _texto(e3.PI_TABELA1), TOL_TABELA1,
          discrepancia=float(np.abs(pi16.reshape(N, N).sum(axis=0) - e3.PI_TABELA1).max())),
        v("Tabela 1: π16(i, j) = π_i p_ij", "pref", "C", "Tabela 1 × P_ref", float(pi16.max()), float(esperado.max()),
          TOL_TABELA1, discrepancia=float(np.abs(pi16 - esperado).max())),
        v("Tabela 1: estacionária de A = P^26 P^26 com P_A = P_B = P_ref", "pref", "C", "Tabela 1", _texto(piA),
          _texto(e3.PI_TABELA1), TOL_TABELA1, discrepancia=float(np.abs(piA - e3.PI_TABELA1).max())),
    ]


# ------------------------------------------------------------ figuras

def figura_sazonalidade(perfil: pd.DataFrame, pi: np.ndarray, base: Path) -> list[Path]:
    """Fração das semanas no nível 4 por SE (ES): observada × cadeia periódica (P̂_A, P̂_B) × π homogênea."""
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(4.6, 2.6), constrained_layout=True)
        ax.axvspan(0.5, PASSOS + 0.5, color="0.93", linewidth=0, zorder=0)
        ax.plot(perfil["SE"], perfil[f"observado_p{NIVEL_ALTO}"], linestyle="none", marker="o", markersize=3,
                markerfacecolor="white", color="black", label="observado (78 municípios, 2015–2025)")
        ax.plot(perfil["SE"], perfil[f"modelo_p{NIVEL_ALTO}"], color="black", linewidth=1.2,
                label=r"cadeia periódica: $\hat P_A$ (SE 1–26), $\hat P_B$ (SE 27–52)")
        ax.axhline(pi[NIVEL_ALTO - 1], color="0.45", linewidth=1.0, linestyle="--", label=r"cadeia homogênea: $\pi_4$")
        ax.text(PASSOS / 2, 0.97, "estação A", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6)
        ax.text(PASSOS * 1.5, 0.97, "estação B", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6)
        ax.set_xlim(0.5, SEMANAS_ANO + 0.5)
        topo = float(np.nanmax(perfil[[f"observado_p{NIVEL_ALTO}", f"modelo_p{NIVEL_ALTO}"]].to_numpy()))
        ax.set_ylim(0.0, 1.2 * topo)            # folga para os rótulos das estações acima dos dados
        ax.set_xlabel("semana epidemiológica do ano")
        ax.set_ylabel("fração no nível 4")
        ax.yaxis.set_major_formatter(formatador_virgula(2))
        ax.legend(frameon=False, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.88))
        return salvar_figura(fig, base)


def figura_pi4_populacao(tab: pd.DataFrame, base: Path) -> list[Path]:
    """π_4 × população (Censo 2022, escala log) dos elegíveis, com IC 95% do bootstrap; Serra e Vitória destacados."""
    destaque = {comum.GEOCODE_SERRA: ("s", "Serra", (6, -2), "left"),
                comum.GEOCODE_ESCOLHIDO: ("^", "Vitória", (-5, 5), "right")}
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(4.6, 3.0), constrained_layout=True)
        ax.vlines(tab["populacao_censo2022"], tab["pi4_ic95_inf"], tab["pi4_ic95_sup"], color="0.75", linewidth=1.2,
                  zorder=1, label="IC 95% (bootstrap paramétrico)")
        outros = ~tab["geocode"].isin(list(destaque))
        ax.plot(tab.loc[outros, "populacao_censo2022"], tab.loc[outros, "pi4"], linestyle="none", marker="o",
                markersize=4, markerfacecolor="white", color="black", zorder=2, label="demais elegíveis")
        for g, (marcador, rotulo, desloc, alinhamento) in destaque.items():
            linha = tab[tab["geocode"] == g].iloc[0]
            ax.plot(linha["populacao_censo2022"], linha["pi4"], linestyle="none", marker=marcador, markersize=6,
                    color="black", zorder=3, label=rotulo)
            ax.annotate(rotulo, (linha["populacao_censo2022"], linha["pi4"]), xytext=desloc, ha=alinhamento,
                        textcoords="offset points", fontsize=7)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: milhar(int(round(x)))))
        ax.set_xlabel("população (Censo 2022, escala log)")
        ax.set_ylabel(r"$\pi_4$ (fração de longo prazo no nível 4)")
        ax.yaxis.set_major_formatter(formatador_virgula(1))
        ax.set_ylim(0.0, None)
        ax.legend(frameon=False, fontsize=6, loc="upper left")
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.12g")
    return caminho


def main(destino: Path = comum.DIR_RESULTS, manifesto: Path = comum.MANIFESTO,
         raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 8 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    series = comum.carregar_series(manifesto, raiz)
    cont = e2.contagens(series)
    todas = [series[g] for g in sorted(series)]

    saz = analisar_sazonalidade(todas, cont["es"].C)
    ordens = {"serra": analisar_ordem("serra", [series[comum.GEOCODE_SERRA]],
                                      cbind.stationary_solve(cbind.estimate_P(cont["serra"].C, 0.0))),
              "es": analisar_ordem("es", todas, cbind.stationary_solve(cbind.estimate_P(cont["es"].C, 0.0)))}
    rng = np.random.default_rng(comum.SEMENTE)  # um gerador, municípios em ordem crescente de geocódigo
    mun = analisar_municipios(series, destino, rng)

    _csv(saz["matrizes"], tabelas / "e8_sazonal_matrizes.csv")
    _csv(saz["teste"], tabelas / "e8_homogeneidade.csv")
    _csv(saz["anual"], tabelas / "e8_matriz_anual.csv")
    _csv(saz["distribuicoes"], tabelas / "e8_distribuicoes.csv")
    _csv(saz["perfil"], tabelas / "e8_perfil_sazonal.csv")
    for chave, arquivo in (("ordem", "e8_ordem"), ("P16", "e8_P16"), ("pi16", "e8_pi16"),
                           ("marginais", "e8_marginais")):
        _csv(pd.concat([o[chave] for o in ordens.values()], ignore_index=True), tabelas / f"{arquivo}.csv")
    _csv(pd.DataFrame([o["resumo"] for o in ordens.values()]), tabelas / "e8_ordem_resumo.csv")
    _csv(mun["municipios"], tabelas / "e8_municipios.csv")
    _csv(mun["top"], tabelas / "e8_top10_pi4.csv")
    ver = pd.DataFrame(saz["verificacoes"] + [x for o in ordens.values() for x in o["verificacoes"]]
                       + mun["verificacoes"] + verificar_tabela1(), columns=comum.COLUNAS_VERIFICACAO)
    _csv(ver, tabelas / "verificacao_e8.csv")
    figura_sazonalidade(saz["perfil"], saz["pi"], figuras / "e8_sazonalidade")
    figura_pi4_populacao(mun["municipios"], figuras / "e8_pi4_populacao")

    t = saz["teste"].iloc[0]
    principal = ordens["serra"]["ordem"].query("convencao_parametros == 'suporte_agregado'").iloc[0]
    resumo = {"verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
              "G2_sazonal": (round(float(t["G2"]), 2), int(t["gl"]), round(float(t["quantil_0_95"]), 2)),
              "ordem_serra_BIC": int(principal["ordem_preferida_BIC"]), "elegiveis": len(mun["municipios"])}
    print(f"[etapa8] {resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas; "
          f"G² sazonal (G², gl, q95) = {resumo['G2_sazonal']}; ordem preferida pelo BIC em Serra: "
          f"{resumo['ordem_serra_BIC']}; {resumo['elegiveis']} municípios elegíveis.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 8: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e8.csv)")
    return resumo


if __name__ == "__main__":
    main()
# [/IA]
