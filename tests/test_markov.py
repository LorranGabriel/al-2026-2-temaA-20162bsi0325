# [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – testes pytest: Tabela 1 via ctypes, propriedades e C × numpy
"""Testes automatizados (critério R3).

Três grupos:

1. **Tabela 1 via ctypes**: os valores de conferência do enunciado, com erro
   absoluto < 1e-6, calculados pelo núcleo C (``src.cbind``).
2. **Concordância C × numpy**: cada grandeza central calculada em C é
   comparada com o caminho independente de ``src.markov``.
3. **Propriedades e casos-limite**: P̂·1 = 1, soma de C = nº de transições,
   série pequena com lacuna construída à mão, Kac, B·1 = 1 e erros.

Toda aleatoriedade usa ``numpy.random.default_rng(2026)``.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from src import cbind
from src import markov as ref

TOL_REF = 1e-6  # erro absoluto exigido para a Tabela 1

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])
PI_REF = np.array([0.498970, 0.205954, 0.174125, 0.120951])
ESPECTRO_REF = np.array([1.0, 0.869971, 0.618816, 0.461213])
E1 = np.array([1.0, 0.0, 0.0, 0.0])
E4 = np.array([0.0, 0.0, 0.0, 1.0])
UNIFORME = np.full(4, 0.25)


def _proximo(obtido, esperado, tol=TOL_REF):
    assert_allclose(obtido, esperado, rtol=0, atol=tol)


# =========================================================== 1. Tabela 1 (C)

def test_tabela1_pi_sistema_linear_C():
    _proximo(cbind.stationary_solve(P_REF), PI_REF)


def test_tabela1_espectro_e_meia_vida():
    w = ref.espectro(P_REF)
    assert np.max(np.abs(w.imag)) < 1e-12
    _proximo(w.real, ESPECTRO_REF)
    _proximo(ref.meia_vida(P_REF), 4.976086)


def test_tabela1_menor_k_primitividade():
    k = cbind.primitivity_index(P_REF)
    assert k == 2
    assert k == ref.indice_primitividade(P_REF)
    assert k <= cbind.wielandt(4) == 10


def test_tabela1_e1_P4():
    P4, produtos = cbind.matpow(P_REF, 4)
    _proximo(P4[0], [0.728667, 0.172331, 0.077617, 0.021385])
    assert produtos == 2
    _proximo(cbind.evolve(P_REF, E1, 4)[4], P4[0], tol=1e-15)


def test_tabela1_distancia_e1_P20():
    P20, _ = cbind.matpow(P_REF, 20)
    pi = cbind.stationary_solve(P_REF)
    _proximo(cbind.dist1(P20[0], pi), 0.045556)


def test_tabela1_primeira_passagem_e_kac():
    M = cbind.first_passage(P_REF)
    _proximo(M[0, 3], 46.873065)
    _proximo(M[3, 0], 17.035647)
    _proximo(np.diag(M), [2.004128, 4.855455, 5.743011, 8.267802])
    assert cbind.kac_check(M, cbind.stationary_solve(P_REF)) < 1e-10


def test_tabela1_absorcao_nivel4():
    cadeia = cbind.absorbing_chain(P_REF, [0, 0, 0, 1])
    _proximo(cadeia["t"], [46.873065, 39.473684, 26.470588])
    _proximo(cadeia["var"], [1788.363542, 1732.320352, 1427.271899])


def test_tabela1_probabilidades_absorcao_e_B1():
    B = cbind.absorbing_chain(P_REF, [1, 0, 0, 1])["B"]
    _proximo(B, [[0.742718, 0.257282], [0.461165, 0.538835]])
    _proximo(B.sum(axis=1), np.ones(2), tol=1e-12)


# =================================================== 2. concordância C × numpy

@pytest.mark.parametrize("pi0", [E1, E4, UNIFORME], ids=["e1", "e4", "uniforme"])
def test_pi_tres_metodos_concordam(pi0):
    """Etapa 3: sistema (C), potências (C) e autovetor (numpy) até 1e-10."""
    pi_sis = cbind.stationary_solve(P_REF)
    res = cbind.power_method(P_REF, pi0, tol=1e-12)
    pi_aut = ref.estacionaria_autovetor(P_REF)
    assert res.convergiu
    assert res.diferencas[-1] < 1e-12 <= res.diferencas[-2]
    assert cbind.dist1(res.pi, pi_sis) < 1e-10
    assert cbind.dist1(pi_aut, pi_sis) < 1e-10
    assert cbind.dist1(ref.estacionaria_sistema(P_REF), pi_sis) < 1e-12
    assert cbind.dist1(cbind.vecmat(pi_sis, P_REF), pi_sis) < 1e-14  # resíduo


def test_traco_e_determinante_conferem_espectro():
    """Etapa 4: soma dos autovalores = traço; produto = det (tol 1e-10)."""
    w = ref.espectro(P_REF)
    assert abs(w.sum() - np.trace(P_REF)) < 1e-10
    assert abs(np.prod(w) - cbind.det(P_REF)) < 1e-10
    assert abs(cbind.det(P_REF) - np.linalg.det(P_REF)) < 1e-14


def test_P52_quatro_caminhos():
    """Etapa 4: quadrados sucessivos (C) × repetida (C) × VΛⁿV⁻¹ × matrix_power."""
    P52, produtos = cbind.matpow(P_REF, 52)
    assert produtos == 7  # floor(log2 52) + popcount(52) - 1 = 5 + 2
    assert cbind.dist1(P52, cbind.matpow_repeated(P_REF, 52)) < 1e-13
    assert cbind.dist1(P52, ref.potencia_diagonalizacao(P_REF, 52)) < 1e-12
    assert cbind.dist1(P52, ref.potencia_numpy(P_REF, 52)) < 1e-13
    assert cbind.check_stochastic(P52, 1e-12)[0]
    _, V, _ = ref.diagonalizar(P_REF)
    assert np.isfinite(ref.kappa1(V))


def test_M_sistemas_C_vs_matriz_fundamental_Z():
    """Etapa 5: M por quatro sistemas 3×3 (C) × fórmula com Z (numpy)."""
    assert np.max(np.abs(cbind.first_passage(P_REF) - ref.primeira_passagem_Z(P_REF))) < 1e-10


@pytest.mark.parametrize("mascara", [[0, 0, 0, 1], [1, 0, 0, 1]], ids=["abs4", "abs1e4"])
def test_absorvente_C_vs_numpy(mascara):
    """Etapa 6: N, t, Var e B por C (N·1, N·R) × numpy (inv, solve)."""
    c = cbind.absorbing_chain(P_REF, mascara)
    r = ref.cadeia_absorvente(P_REF, mascara)
    for chave in ("Q", "R"):
        assert np.array_equal(c[chave], r[chave])
    for chave, tol in (("N", 1e-11), ("t", 1e-10), ("var", 1e-8), ("B", 1e-12)):
        assert np.max(np.abs(c[chave] - r[chave])) < tol, chave


def test_neumann_converge_para_N():
    """Etapa 6(d): ||S_K − N|| decresce com K; S_K (C) = S_K (numpy)."""
    Q, _ = cbind.absorbing_split(P_REF, [0, 0, 0, 1])
    N = cbind.fundamental(Q)
    erros = []
    for K in (10, 100, 1000, 3000):
        S, qk = cbind.neumann_partial(Q, K)
        erros.append(cbind.dist1(S, N))
        assert cbind.dist1(S, ref.neumann_parcial(Q, K)) < 1e-9
        assert qk < 1.0 or K == 10
    assert all(a > b for a, b in zip(erros, erros[1:]))
    assert erros[-1] < 1e-9


@pytest.mark.parametrize("n", [2, 4, 7, 16])
def test_eliminacao_gaussiana_vs_lapack(n):
    """solve, inverse e det do C contra numpy.linalg (LAPACK) em matrizes aleatórias."""
    rng = np.random.default_rng(2026)
    A = rng.standard_normal((n, n)) + n * np.eye(n)
    B = rng.standard_normal((n, 3))
    assert_allclose(cbind.solve(A, B), np.linalg.solve(A, B), rtol=1e-10, atol=1e-12)
    assert_allclose(cbind.solve(A, B[:, 0]), np.linalg.solve(A, B[:, 0]), rtol=1e-10, atol=1e-12)
    assert_allclose(cbind.inverse(A), np.linalg.inv(A), rtol=1e-10, atol=1e-12)
    assert_allclose(cbind.det(A), np.linalg.det(A), rtol=1e-10)
    assert_allclose(cbind.matmul(A, B), A @ B, rtol=1e-13, atol=1e-13)
    assert_allclose(cbind.norm1(A), np.linalg.norm(A, 1), rtol=1e-15)
    assert_allclose(cbind.norminf(A), np.linalg.norm(A, np.inf), rtol=1e-15)


def test_estacionaria_cadeia_16_estados_aleatoria():
    """C × numpy também para n = 16 (dimensão da cadeia de 2ª ordem da Etapa 8)."""
    rng = np.random.default_rng(2026)
    P = ref.estimar_P(rng.integers(1, 30, size=(16, 16)))
    pi_c = cbind.stationary_solve(P)
    assert cbind.dist1(pi_c, ref.estacionaria_autovetor(P)) < 1e-12
    assert cbind.dist1(cbind.power_method(P, np.full(16, 1 / 16)).pi, pi_c) < 1e-10
    assert cbind.kac_check(cbind.first_passage(P), pi_c) < 1e-10


# =================================================== 3. propriedades e limites

@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_P_hat_estocastica(alpha):
    """Etapa 2: P̂ ≥ 0 e P̂·1 = 1 (tol 1e-12), C × numpy."""
    rng = np.random.default_rng(2026)
    C = rng.integers(0, 60, size=(4, 4)).astype(float)
    C[:, 0] += 1  # garante n_i > 0 para alpha = 0
    P_c = cbind.estimate_P(C, alpha)
    ok, err, menor = cbind.check_stochastic(P_c, 1e-12)
    assert ok and err <= 1e-12 and menor >= 0
    assert ref.eh_estocastica(P_c, 1e-12)[0]
    assert np.max(np.abs(P_c - ref.estimar_P(C, alpha))) < 1e-15


def test_linha_sem_transicoes():
    C = np.array([[3.0, 1.0], [0.0, 0.0]])
    with pytest.raises(cbind.MarkovError) as exc:
        cbind.estimate_P(C, 0.0)
    assert exc.value.codigo == cbind.MK_ERR_ZERO_ROW
    _proximo(cbind.estimate_P(C, 0.5)[1], [0.5, 0.5], tol=1e-15)


def test_contagem_serie_com_lacuna_feita_a_mao():
    """Série construída à mão (mesma de tests/c/test_markov.c).

    ord: 100 101 102 103 | 105 106 107 108 109   (lacuna: falta a semana 104)
    nív:   1   1   2   2 |   3   0   3   4   4   (0 = semana sem nível)
    Válidas: 1→1, 1→2, 2→2, 3→4, 4→4. Inválidas: 103→105 (lacuna) e os dois
    pares que envolvem a semana 106 sem nível.
    """
    ordem = [100, 101, 102, 103, 105, 106, 107, 108, 109]
    nivel = [1, 1, 2, 2, 3, 0, 3, 4, 4]
    esperado = np.zeros((4, 4))
    for i, j in [(1, 1), (1, 2), (2, 2), (3, 4), (4, 4)]:
        esperado[i - 1, j - 1] = 1
    C, nv = cbind.count_transitions(nivel, ordem)
    assert nv == 5 and C.sum() == nv
    assert np.array_equal(C, esperado)
    C2, nv2 = ref.contar_transicoes(nivel, ordem)
    assert nv2 == 5 and np.array_equal(C2, esperado)


def test_contagem_aleatoria_C_vs_numpy():
    """Soma de C = nº de transições válidas; C e numpy contam igual."""
    rng = np.random.default_rng(2026)
    ordem = np.cumsum(rng.choice([1, 1, 1, 1, 2, 3], size=600))  # lacunas ocasionais
    nivel = rng.integers(0, 5, size=600)  # 0 = sem nível
    C, nv = cbind.count_transitions(nivel, ordem)
    C2, nv2 = ref.contar_transicoes(nivel, ordem)
    assert nv == nv2 and C.sum() == nv
    assert np.array_equal(C, C2)


def test_semana_duplicada_rejeitada():
    with pytest.raises(cbind.MarkovError) as exc:
        cbind.count_transitions([1, 2, 2], [10, 11, 11])
    assert exc.value.codigo == cbind.MK_ERR_ARG
    with pytest.raises(ValueError):
        ref.contar_transicoes([1, 2, 2], [10, 11, 11])


def test_erros_e_resultados_negativos():
    with pytest.raises(cbind.MarkovError) as exc:
        cbind.solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 1.0])
    assert exc.value.codigo == cbind.MK_ERR_SINGULAR
    assert cbind.det([[1.0, 2.0], [2.0, 4.0]]) == 0.0
    periodica = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert cbind.primitivity_index(periodica) is None
    res = cbind.power_method(periodica, [1.0, 0.0], max_iter=50)
    assert not res.convergiu and res.iteracoes == 50
    ok, _, menor = cbind.check_stochastic([[1.2, -0.2], [0.5, 0.5]])
    assert not ok and menor < 0


def test_mensagens_de_erro_conhecidas():
    for codigo in range(-10, 1):
        assert cbind.mensagem_erro(codigo) != "código de erro desconhecido"
    assert cbind.mensagem_erro(42) == "código de erro desconhecido"
# [/IA]
