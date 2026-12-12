# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes das afirmações do Capítulo 2 (relatorio/secoes/fundamentacao.tex)
"""Conferência numérica das afirmações demonstradas na Fundamentação teórica.

Cada teste corresponde a uma proposição, lema ou corolário do arquivo
``relatorio/secoes/fundamentacao.tex``, ou à Tabela de flops do mesmo
capítulo. Sempre que possível, a afirmação é conferida por um caminho
diferente daquele usado na demonstração (por exemplo, Var do tempo de
absorção por somas de caudas, e não por (2N − I)t).

Os valores da Tabela 1 já são testados em ``test_markov.py``. Aqui o alvo
são as identidades gerais (decomposição espectral com c_k = π(0)u_k, soma
telescópica de Neumann, equação de primeiro passo também para i = j, forma
matricial de Kac, invertibilidade da matriz da estacionária) e as fórmulas
de custo. Toda aleatoriedade usa ``numpy.random.default_rng(2026)``.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from src import cbind
from src.comum import SEMENTE

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])
PARTIDAS = {"e1": np.eye(4)[0], "e4": np.eye(4)[3], "uniforme": np.full(4, 0.25)}
TOL = 1e-10


def _estocasticas_aleatorias(rng: np.random.Generator, n: int, zeros: float = 0.0) -> np.ndarray:
    """Matriz estocástica n×n com fração ``zeros`` de entradas anuladas; um ciclo 0→1→…→0
    positivo garante irredutibilidade."""
    A = rng.random((n, n))
    A[rng.random((n, n)) < zeros] = 0.0
    A[np.arange(n), (np.arange(n) + 1) % n] += 0.1
    return A / A.sum(axis=1, keepdims=True)


def _sem_j(P: np.ndarray, j: int) -> np.ndarray:
    """P_(j): P sem a linha e a coluna j."""
    k = [i for i in range(P.shape[0]) if i != j]
    return P[np.ix_(k, k)]


# ------------------------------------------------ Proposições 1 e 2

def test_prop1_produto_e_potencias_estocasticas():
    rng = np.random.default_rng(SEMENTE)
    for n in (2, 4, 7, 16):
        A = _estocasticas_aleatorias(rng, n, zeros=0.5)
        B = _estocasticas_aleatorias(rng, n, zeros=0.5)
        ok, desvio, minimo = cbind.check_stochastic(cbind.matmul(A, B))
        assert ok and desvio < 1e-14 and minimo >= 0.0
        for k in (0, 1, 2, 13, 52, 200):
            ok, desvio, minimo = cbind.check_stochastic(cbind.matpow(A, k)[0], tol=1e-12)
            assert ok and minimo >= 0.0, (n, k, desvio)


def test_prop2_autovalor_1_e_disco_unitario():
    rng = np.random.default_rng(SEMENTE)
    for n in (2, 4, 9, 16):
        for zeros in (0.0, 0.6):
            P = _estocasticas_aleatorias(rng, n, zeros)
            assert abs(cbind.norminf(P) - 1.0) < 1e-15           # ||P||_∞ = 1
            w = np.linalg.eigvals(P)
            assert np.min(np.abs(w - 1.0)) < 1e-10               # 1 é autovalor
            assert np.max(np.abs(w)) <= 1.0 + 1e-12              # |λ| <= 1
            # autovalores à esquerda = autovalores de Pᵀ: mesmo conjunto
            wl = np.linalg.eigvals(P.T)
            assert max(np.min(np.abs(wl - x)) for x in w) < 1e-8


# ------------------------------------------------ Proposição 3 e consequências

@pytest.mark.parametrize("nome", ["ref", "aleatoria6"])
def test_prop3_decomposicao_com_ck_igual_pi0_uk(nome):
    P = P_REF if nome == "ref" else _estocasticas_aleatorias(np.random.default_rng(SEMENTE), 6)
    pi = cbind.stationary_solve(P)
    w, V = np.linalg.eig(P)
    ordem = np.argsort(-np.abs(w))
    w, V = w[ordem], V[:, ordem]
    Vi = np.linalg.inv(V)
    assert abs(w[0] - 1.0) < 1e-12
    for x0 in (np.eye(P.shape[0])[0], np.eye(P.shape[0])[-1], np.full(P.shape[0], 1.0 / P.shape[0])):
        c = x0 @ V                                               # c_k = π(0) u_k
        assert_allclose((c[0] * Vi[0]).real, pi, rtol=0, atol=TOL)   # termo k = 1 é π
        for t in (0, 1, 5, 20, 52):
            esquerda = x0 @ cbind.matpow(P, t)[0] - pi
            direita = sum(c[k] * w[k] ** t * Vi[k] for k in range(1, len(w)))
            assert np.max(np.abs(direita.imag)) < TOL
            assert_allclose(direita.real, esquerda, rtol=0, atol=TOL)


def test_prop3_iteracoes_do_metodo_das_potencias_previstas_por_lambda2():
    """Consequência (iii): nº de iterações ≈ 1 + ln(ε/d1)/ln|λ2| e razão das diferenças → |λ2|."""
    lam2 = np.sort(np.abs(np.linalg.eigvals(P_REF)))[::-1][1]
    for x0 in PARTIDAS.values():
        r = cbind.power_method(P_REF, x0, 1e-12)
        assert r.convergiu
        previstas = 1.0 + np.log(1e-12 / r.diferencas[0]) / np.log(lam2)
        assert abs(r.iteracoes - previstas) <= 0.05 * previstas
        assert abs(r.diferencas[-1] / r.diferencas[-2] - lam2) < 1e-3
        assert abs(r.pi.sum() - 1.0) < 1e-13                     # sem renormalização (Prop. 1)


# ------------------------------------------------ Lema da estacionária

def test_lema_matriz_da_estacionaria_invertivel_e_hipotese_necessaria():
    rng = np.random.default_rng(SEMENTE)
    for P in (P_REF, _estocasticas_aleatorias(rng, 8, zeros=0.7)):
        n = P.shape[0]
        A = P.T - np.eye(n)
        assert np.max(np.abs(A.sum(axis=0))) < 1e-15             # linhas de A somam o vetor nulo
        At = A.copy()
        At[-1] = 1.0
        assert abs(np.linalg.det(At)) > 1e-8
        assert_allclose(np.linalg.solve(At, np.eye(n)[-1]), cbind.stationary_solve(P), rtol=0, atol=1e-12)
    # redutível com duas classes fechadas: autoespaço de 1 com dimensão 2 → matriz trocada singular
    R = np.zeros((4, 4))
    R[:2, :2] = [[0.5, 0.5], [0.5, 0.5]]
    R[2:, 2:] = [[0.3, 0.7], [0.6, 0.4]]
    with pytest.raises(cbind.MarkovError):
        cbind.stationary_solve(R)


# ------------------------------------------------ Proposição 4 (Neumann)

@pytest.mark.parametrize("caso", ["ref_4_absorvente", "norma_Q_igual_1"])
def test_prop4_telescopica_resto_e_cota(caso):
    # Nos dois casos Q tem uma linha de soma 1, logo ||Q||_∞ = 1 e o menor m com ||Q^m||_∞ < 1 é 2
    # (em P_ref, p_14 = 0: o nível 1 não chega ao 4 em um passo; mesma situação de Vitória na Etapa 6).
    if caso == "ref_4_absorvente":
        Q = P_REF[:3, :3]
    else:
        Q = np.array([[0.0, 1.0], [0.5, 0.0]])
    assert cbind.norminf(Q) == 1.0
    assert cbind.norminf(cbind.matpow(Q, 2)[0]) < 1.0
    I = np.eye(Q.shape[0])
    N = cbind.fundamental(Q)
    for K in (0, 1, 5, 50, 500):
        S, _ = cbind.neumann_partial(Q, K)
        QK1 = cbind.matpow(Q, K + 1)[0]
        assert_allclose((I - Q) @ S, I - QK1, rtol=0, atol=1e-11)
        assert_allclose(S @ (I - Q), I - QK1, rtol=0, atol=1e-11)
        assert_allclose(N - S, QK1 @ N, rtol=0, atol=1e-9)
        assert cbind.norminf(N - S) <= cbind.norminf(QK1) * cbind.norminf(N) * (1 + 1e-12) + 1e-12


def test_lema_alcance_caudas_por_cadeia_com_j_absorvente():
    """(P_(j)^s 1)_k = Pr(T_j > s | X_0 = k), conferido tornando j absorvente em P."""
    rng = np.random.default_rng(SEMENTE)
    for P in (P_REF, _estocasticas_aleatorias(rng, 6, zeros=0.7)):
        n = P.shape[0]
        for j in range(n):
            Qj = _sem_j(P, j)
            assert cbind.norminf(cbind.matpow(Qj, n - 1)[0]) < 1.0
            Pabs = P.copy()
            Pabs[j] = np.eye(n)[j]
            outros = [k for k in range(n) if k != j]
            for s in (1, 2, 7, 30):
                cauda = 1.0 - cbind.matpow(Pabs, s)[0][outros, j]
                assert_allclose(cbind.matpow(Qj, s)[0].sum(axis=1), cauda, rtol=0, atol=1e-12)


def test_corolario_absorvente_por_somas_de_caudas_e_limite_de_P():
    """t = Σ Pr(T>s), E[T²] = Σ (2s+1) Pr(T>s) e B = lim P^s (caminhos sem N)."""
    cad = cbind.absorbing_chain(P_REF, [0, 0, 0, 1])
    Q = cad["Q"]
    cauda = np.ones(3)
    t = np.zeros(3)
    m2 = np.zeros(3)
    s = 0
    while cauda.max() > 1e-17:
        t += cauda
        m2 += (2 * s + 1) * cauda
        cauda = Q @ cauda
        s += 1
    assert_allclose(cad["t"], t, rtol=1e-12)
    assert_allclose(cad["var"], m2 - t ** 2, rtol=1e-10)
    # transientes {2, 3}, absorventes {1, 4}: B = bloco (transientes, absorventes) de P^s, s grande
    cad2 = cbind.absorbing_chain(P_REF, [1, 0, 0, 1])
    Pabs = P_REF.copy()
    Pabs[0], Pabs[3] = np.eye(4)[0], np.eye(4)[3]
    assert_allclose(cad2["B"], cbind.matpow(Pabs, 4096)[0][np.ix_([1, 2], [0, 3])], rtol=0, atol=1e-12)
    assert_allclose(cad2["B"].sum(axis=1), 1.0, rtol=0, atol=1e-14)


# ------------------------------------------------ Proposição 5 e Kac

def test_prop5_primeiro_passo_para_todo_i_j_e_kac_matricial():
    rng = np.random.default_rng(SEMENTE)
    for P in (P_REF, _estocasticas_aleatorias(rng, 7, zeros=0.6)):
        n = P.shape[0]
        M = cbind.first_passage(P)
        D = np.diag(np.diag(M))
        E = np.ones((n, n))
        assert_allclose(M, E + P @ (M - D), rtol=1e-12)          # (2) inclusive i = j
        pi = cbind.stationary_solve(P)
        assert_allclose(pi @ D, np.ones(n), rtol=1e-11)          # π D = 1ᵀ (Kac)
        for j in range(n):
            Qj = _sem_j(P, j)
            outros = [k for k in range(n) if k != j]
            # solução única de (I − P_(j)) x = 1, conferida pela soma de caudas Σ_s P_(j)^s 1
            soma, cauda = np.zeros(n - 1), np.ones(n - 1)
            while cauda.max() > 1e-17:
                soma += cauda
                cauda = Qj @ cauda
            assert_allclose(M[outros, j], soma, rtol=1e-11)


# ------------------------------------------------ Tabela de flops

def _flops_eliminar(n: int, r: int) -> int:
    """Transcrição dos laços de ``eliminar`` (markov.c): 1 divisão, 2(n−k−1) em a e 2r em x por linha i > k."""
    f = 0
    for k in range(n):
        for _ in range(k + 1, n):
            f += 1 + 2 * (n - (k + 1)) + 2 * r
    return f


def _flops_regressiva(n: int, r: int) -> int:
    """``substituir_regressiva``: por linha i e coluna c, 2(n−1−i) flops do somatório e 1 divisão."""
    return sum(r * (2 * (n - 1 - i) + 1) for i in range(n))


def _flops_solve(n: int, r: int) -> int:
    return _flops_eliminar(n, r) + _flops_regressiva(n, r)


def _formula_solve(n: int, r: int) -> int:
    """Equação de custo do texto: n(n−1)/2 + n(n−1)(2n−1)/3 + r(2n² − n)."""
    return n * (n - 1) // 2 + (n - 1) * n * (2 * n - 1) // 3 + r * (2 * n * n - n)


def _produtos_matpow(k: int) -> int:
    """Transcrição do laço de ``mk_matpow``: 1º fator copiado, último quadrado omitido."""
    produtos, tem_y, e = 0, False, k
    while True:
        if e & 1:
            if tem_y:
                produtos += 1
            tem_y = True
        e >>= 1
        if e == 0:
            return produtos
        produtos += 1


def test_flops_formulas_fechadas_conferem_com_os_lacos():
    for n in range(1, 30):
        for r in sorted({1, 2, n}):
            assert _flops_solve(n, r) == _formula_solve(n, r), (n, r)
        assert _flops_eliminar(n, 0) + n == n * (n - 1) // 2 + (n - 1) * n * (2 * n - 1) // 3 + n  # mk_det
        assert sum(2 for _ in range(n ** 3)) == 2 * n ** 3                                         # matmul i-l-j
        if n >= 2:
            fp = sum(_flops_solve(n - 1, 1) + 2 * (n - 1) for _ in range(n))                       # mk_first_passage
            assert fp == n * (_formula_solve(n - 1, 1) + 2 * (n - 1))
    # coluna "n = 4" da tabela do texto
    assert (_formula_solve(4, 1), _formula_solve(4, 4)) == (62, 146)
    assert _flops_eliminar(4, 0) + 4 == 38
    assert 4 * (_formula_solve(3, 1) + 6) == 136
    assert 2 * 4 ** 2 + 2 * 4 == 40
    assert (_produtos_matpow(52) * 2 * 4 ** 3, 51 * 2 * 4 ** 3) == (896, 6528)


def test_matpow_C_conta_floor_log2_mais_popcount_menos_1():
    for k in list(range(1, 2049)) + [4095, 4096, 100_000]:
        esperado = (k.bit_length() - 1) + bin(k).count("1") - 1
        assert _produtos_matpow(k) == esperado
        if k <= 2048 or k in (4095, 4096):
            assert cbind.matpow(P_REF, k)[1] == esperado, k
    assert cbind.matpow(P_REF, 52)[1] == 7
# [/IA]
