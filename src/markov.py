# [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – implementação de referência em numpy (caminho independente)
"""Implementação de referência em numpy: o **segundo caminho** de verificação.

Cada grandeza central calculada em C (:mod:`src.cbind`) tem aqui um cálculo
por método e implementação diferentes. Os métodos das funções de biblioteca
usadas (regra 9 do plano / Seção 7 do enunciado):

* ``numpy.linalg.eig`` / ``eigvals`` — LAPACK ``dgeev``: balanceamento,
  redução à forma de Hessenberg superior por reflexões de Householder
  (custo ≈ (10/3)n³) e algoritmo QR com deslocamentos (shift duplo implícito
  de Francis), que converge para a forma de Schur real; os autovetores saem
  por substituição regressiva na forma de Schur. Devolve autovetores à
  DIREITA; o autovetor à esquerda de P é o autovetor à direita de Pᵀ.
* ``numpy.linalg.solve`` — LAPACK ``dgesv``: fatoração PA = LU com
  pivotamento parcial (``dgetrf``) e duas substituições triangulares
  (``dgetrs``). Mesmo algoritmo do C, implementação independente (LAPACK
  bloqueado, ordem de operações diferente).
* ``numpy.linalg.inv`` — ``dgesv`` com B = I (LU + n pares de substituições).
* ``numpy.linalg.det`` — produto da diagonal de U em PA = LU (``dgetrf``),
  com o sinal da permutação.
* ``numpy.linalg.matrix_power`` — exponenciação binária (quadrados
  sucessivos), o mesmo algoritmo de ``mk_matpow``; por isso o caminho
  independente para Pⁿ é a diagonalização V Λⁿ V⁻¹.
* ``numpy.linalg.norm(·, 1)`` — máxima soma absoluta de coluna.
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------ contagens e estimação

def contar_transicoes(level: object, week_ord: object, n: int = 4) -> tuple[np.ndarray, int]:
    """Matriz de contagens por operações vetorizadas (sem laço explícito).

    Um par (t, t+1) é válido se ``week_ord[t+1] - week_ord[t] == 1`` e os dois
    níveis estão em 1..n. As contagens são acumuladas com ``numpy.add.at``.

    Raises:
        ValueError: se ``week_ord`` não é estritamente crescente.
    """
    lv = np.asarray(level, dtype=np.int64)
    wo = np.asarray(week_ord, dtype=np.int64)
    if lv.shape != wo.shape or lv.ndim != 1:
        raise ValueError("level e week_ord devem ser 1-D e do mesmo tamanho")
    if np.any(np.diff(wo) <= 0):
        raise ValueError("week_ord deve ser estritamente crescente (sem duplicatas)")
    a, b = lv[:-1], lv[1:]
    valido = (np.diff(wo) == 1) & (a >= 1) & (a <= n) & (b >= 1) & (b <= n)
    C = np.zeros((n, n))
    np.add.at(C, (a[valido] - 1, b[valido] - 1), 1.0)
    return C, int(valido.sum())


def estimar_P(C: object, alpha: float = 0.0) -> np.ndarray:
    """p_ij = (n_ij + α)/(n_i + nα), por broadcasting.

    Raises:
        ValueError: se alguma linha tem n_i = 0 e α = 0.
    """
    c = np.asarray(C, dtype=np.float64)
    n = c.shape[0]
    denom = c.sum(axis=1, keepdims=True) + n * alpha
    if np.any(denom <= 0):
        raise ValueError("linha sem transições observadas com alpha = 0")
    return (c + alpha) / denom


def eh_estocastica(P: object, tol: float = 1e-12) -> tuple[bool, float, float]:
    """(P ≥ 0 e |P·1 − 1| ≤ tol?, max |soma da linha − 1|, menor entrada)."""
    p = np.asarray(P, dtype=np.float64)
    err = float(np.max(np.abs(p.sum(axis=1) - 1.0)))
    menor = float(p.min())
    return bool(menor >= 0.0 and err <= tol), err, menor


# ------------------------------------------------ espectro e estacionária

def espectro(P: object) -> np.ndarray:
    """Autovalores de P ordenados por módulo decrescente (``numpy.linalg.eigvals``)."""
    w = np.linalg.eigvals(np.asarray(P, dtype=np.float64))
    return w[np.argsort(-np.abs(w), kind="stable")]


def meia_vida(P: object) -> float:
    """n_{1/2} = ln(1/2)/ln|λ₂|, com |λ₂| o segundo maior módulo do espectro."""
    return float(np.log(0.5) / np.log(np.abs(espectro(P)[1])))


def estacionaria_autovetor(P: object) -> np.ndarray:
    """π como autovetor à esquerda de λ = 1: autovetor à direita de Pᵀ.

    Escolhe o autovalor mais próximo de 1, toma a parte real do autovetor e
    normaliza para soma 1 (o que também fixa o sinal).
    """
    w, V = np.linalg.eig(np.asarray(P, dtype=np.float64).T)
    k = int(np.argmin(np.abs(w - 1.0)))
    v = np.real(V[:, k])
    return v / v.sum()


def estacionaria_sistema(P: object) -> np.ndarray:
    """π por (Pᵀ − I)πᵀ = 0 com a última equação trocada por π·1 = 1, via ``numpy.linalg.solve``."""
    p = np.asarray(P, dtype=np.float64)
    n = p.shape[0]
    A = p.T - np.eye(n)
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return np.linalg.solve(A, b)


# ------------------------------------------------ diagonalização e potências

def diagonalizar(P: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P = V Λ V⁻¹: devolve (autovalores, V, V⁻¹), possivelmente complexos."""
    w, V = np.linalg.eig(np.asarray(P, dtype=np.float64))
    return w, V, np.linalg.inv(V)


def kappa1(V: object) -> float:
    """Número de condição κ₁(V) = ||V||₁ · ||V⁻¹||₁."""
    v = np.asarray(V)
    return float(np.linalg.norm(v, 1) * np.linalg.norm(np.linalg.inv(v), 1))


def potencia_diagonalizacao(P: object, k: int, tol_imag: float = 1e-10) -> np.ndarray:
    """Pᵏ = V Λᵏ V⁻¹.

    Raises:
        ValueError: se a parte imaginária residual supera ``tol_imag``
            (indicaria diagonalização numericamente problemática).
    """
    w, V, Vinv = diagonalizar(P)
    Pk = (V * w**k) @ Vinv
    imag = float(np.max(np.abs(Pk.imag)))
    if imag > tol_imag:
        raise ValueError(f"parte imaginária residual {imag:.3e} em V Λ^k V^-1")
    return Pk.real


def potencia_numpy(P: object, k: int) -> np.ndarray:
    """Pᵏ por ``numpy.linalg.matrix_power`` (quadrados sucessivos)."""
    return np.linalg.matrix_power(np.asarray(P, dtype=np.float64), k)


def indice_primitividade(P: object, kmax: int | None = None) -> int | None:
    """Menor k ≤ kmax com Pᵏ > 0, por potências da matriz de adjacência 0/1.

    Após cada produto, as entradas positivas são truncadas para 1 (evita
    estouro). ``kmax=None`` usa o limite de Wielandt (n−1)²+1.
    """
    p = np.asarray(P, dtype=np.float64)
    n = p.shape[0]
    kmax = (n - 1) ** 2 + 1 if kmax is None else kmax
    adj = (p > 0).astype(np.int64)
    atual = adj.copy()
    for k in range(1, kmax + 1):
        if np.all(atual > 0):
            return k
        atual = ((atual @ adj) > 0).astype(np.int64)
    return None


# ------------------------------------------------ primeira passagem

def primeira_passagem_Z(P: object, pi: object | None = None) -> np.ndarray:
    """M pela matriz fundamental Z = (I − P + 1π)⁻¹ (Kemeny–Snell).

    m_ij = (z_jj − z_ij)/π_j para i ≠ j e, por definição, m_jj = 1/π_j.
    É um caminho diferente dos sistemas de primeiro passo de ``mk_first_passage``.
    """
    p = np.asarray(P, dtype=np.float64)
    n = p.shape[0]
    v = estacionaria_autovetor(p) if pi is None else np.asarray(pi, dtype=np.float64)
    Z = np.linalg.inv(np.eye(n) - p + np.outer(np.ones(n), v))
    M = (np.diag(Z)[None, :] - Z) / v[None, :]
    M[np.diag_indices(n)] = 1.0 / v
    return M


# ------------------------------------------------ cadeia absorvente

def cadeia_absorvente(P: object, absorvente: object) -> dict[str, np.ndarray]:
    """Q, R, N, t, Var e B por ``numpy.linalg.inv``/``solve``.

    N = inv(I − Q); t e B saem de ``solve`` com (I − Q) diretamente (não de N),
    o que dá um caminho distinto do C, que usa t = N·1 e B = N·R.
    """
    p = np.asarray(P, dtype=np.float64)
    m = np.asarray(absorvente).astype(bool)
    tr, ab = np.flatnonzero(~m), np.flatnonzero(m)
    Q, R = p[np.ix_(tr, tr)], p[np.ix_(tr, ab)]
    I = np.eye(len(tr))
    N = np.linalg.inv(I - Q)
    t = np.linalg.solve(I - Q, np.ones(len(tr)))
    var = (2 * N - I) @ t - t * t
    B = np.linalg.solve(I - Q, R)
    return {"Q": Q, "R": R, "N": N, "t": t, "var": var, "B": B}


def neumann_parcial(Q: object, K: int) -> np.ndarray:
    """Σ_{k=0..K} Qᵏ somando ``matrix_power`` termo a termo."""
    q = np.asarray(Q, dtype=np.float64)
    return sum((np.linalg.matrix_power(q, k) for k in range(K + 1)), np.zeros_like(q))
# [/IA]
