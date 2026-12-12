# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 8 (G², matriz anual, 16 estados, BIC, municípios)
"""Testes da Etapa 8, sem rede.

1. **G² de homogeneidade**: grupos iguais dão 0; caso de uma linha com
   forma fechada (40 ln 2); gl com zero na agregada; fórmula × scipy.
2. **Estações**: contagens numpy × C (segmentos) numa série feita à mão que
   atravessa a SE 26/27 com lacuna.
3. **Regime periódico**: μ_53 = μ_1; com P_A = P_B = P o perfil é constante e igual a π.
4. **Cadeia de 16 estados**: triplas e série de pares numa série com lacuna;
   linhas estocásticas, estrutura (i, j) → (j, k), linha sem dados = linha de
   1ª ordem; ℓ por dois caminhos; convenções de parâmetros.
5. **Tamanho e poder do teste de ordem** em cadeias simuladas de 1ª e de 2ª ordem.
6. **Postos e bootstrap**; **Tabela 1**; **dados congelados**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from src import cbind, comum
from src import etapa1 as e1
from src import etapa3 as e3
from src import etapa8 as e8


def _serie(se, ordinal, nivel) -> comum.Serie:
    df = pd.DataFrame({"SE": np.array(se, dtype=np.int64), "ordinal": np.array(ordinal, dtype=np.int64),
                       "nivel": np.array(nivel, dtype=np.int64)})
    return comum.Serie(1, "X", df, len(se), ())


# ------------------------------------------------- 1. G²

def test_g2_grupos_iguais_e_forma_fechada():
    C = np.array([[5.0, 3, 0, 2], [1, 4, 1, 0], [0, 2, 2, 1], [1, 0, 0, 6]])
    g2, gl, c = e8.g2_homogeneidade([C, C])
    assert g2 == pytest.approx(0.0, abs=1e-12) and c.tolist() == [3, 3, 3, 2] and gl == 7
    A = np.zeros((4, 4)); B = np.zeros((4, 4))
    A[0, 0], B[0, 1] = 10, 10                                  # linha 1: (10, 0) × (0, 10)
    A[1:, 1:] = B[1:, 1:] = np.eye(3)
    g2, gl, _ = e8.g2_homogeneidade([A, B])
    assert g2 == pytest.approx(40 * np.log(2), rel=1e-14) and gl == 1


def test_g2_formula_igual_scipy():
    rng = np.random.default_rng(comum.SEMENTE)
    A = rng.integers(0, 30, size=(4, 4)).astype(float)
    B = rng.integers(0, 30, size=(4, 4)).astype(float)
    A[3, 2] = B[3, 2] = 0                                      # zero estrutural na agregada
    g2, gl, _ = e8.g2_homogeneidade([A, B])
    g2_sp, gl_sp = e8.g2_contingencia([np.vstack([A[i], B[i]]) for i in range(4)])
    assert g2 == pytest.approx(g2_sp, rel=1e-12) and gl == gl_sp == 11


# ------------------------------------------------- 2. estações

def test_contagens_estacao_numpy_igual_C():
    se = [202525, 202526, 202527, 202528, 202530, 202531, 202601, 202602]
    ordinal = [0, 1, 2, 3, 5, 6, 30, 31]
    nivel = [1, 2, 3, 0, 4, 4, 2, 1]
    s = _serie(se, ordinal, nivel)
    np_ = e8.contagens_estacao([s])
    c = e8.contagens_estacao_C([s])
    # A: 25→26 (1→2), 26→27 (2→3, começa na SE 26) e 01→02 (2→1); B: 30→31 (4→4);
    # 27→28 tem semana sem nível, 28→30 atravessa a lacuna e 31→01 também (ordinal 6 → 30)
    assert np_["A"][0, 1] == 1 and np_["A"][1, 2] == 1 and np_["A"][1, 0] == 1 and np_["A"].sum() == 3
    assert np_["B"].sum() == 1 and np_["B"][3, 3] == 1
    for est in ("A", "B"):
        np.testing.assert_array_equal(np_[est], c[est])


# ------------------------------------------------- 3. regime periódico

def test_perfil_periodico():
    PA = np.array([[0.9, 0.1, 0, 0], [0.2, 0.6, 0.2, 0], [0, 0.3, 0.5, 0.2], [0, 0, 0.3, 0.7]])
    PB = e3.P_REF
    A = cbind.matmul(cbind.matpow(PA, 26)[0], cbind.matpow(PB, 26)[0])
    mu = e8.perfil_periodico(PA, PB, cbind.stationary_solve(A))
    np.testing.assert_allclose(mu[-1], mu[0], atol=1e-13)
    mu = e8.perfil_periodico(PB, PB, cbind.stationary_solve(PB))
    np.testing.assert_allclose(mu, np.tile(cbind.stationary_solve(PB), (53, 1)), atol=1e-13)


# ------------------------------------------------- 4. cadeia de 16 estados

def test_triplas_e_serie_de_pares_com_lacuna():
    s = _serie(range(8), [0, 1, 2, 3, 5, 6, 7, 8], [1, 2, 2, 4, 3, 3, 0, 1])
    n3 = e8.triplas([s])
    assert n3.sum() == 2 and n3[0, 1, 1] == 1 and n3[1, 1, 3] == 1     # (1,2,2) e (2,2,4); lacuna e nível 0 cortam
    pares, _ = e8.serie_pares(s)
    assert pares.tolist() == [0, 2, 6, 8, 0, 11, 0, 0]
    np.testing.assert_array_equal(e8.contagens16_C([s]), e8.ampliar(n3))


def test_matriz16_estrutura_e_linha_sem_dados():
    rng = np.random.default_rng(comum.SEMENTE)
    n3 = rng.integers(0, 6, size=(4, 4, 4)).astype(float)
    n3[3, 2] = 0                                                 # par (4, 3) sem dados
    P, vazias = e8.matriz16(n3)
    assert vazias.sum() == 1 and vazias[4 * 3 + 2]
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-15)
    for i in range(4):
        for j in range(4):
            fora = np.ones(16, dtype=bool)
            fora[4 * j:4 * j + 4] = False
            assert not P[4 * i + j, fora].any()
    p1 = n3.sum(axis=0) / n3.sum(axis=0).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(P[4 * 3 + 2, 8:12], p1[2], atol=1e-15)
    np.testing.assert_allclose(e8.matriz16_C(n3), P, atol=1e-15)


def test_loglik_dois_caminhos_e_ordem1_exata():
    rng = np.random.default_rng(comum.SEMENTE)
    n3 = rng.integers(0, 9, size=(4, 4, 4)).astype(float)
    l1, l2 = e8.loglik(n3)
    assert l1 == pytest.approx(e8.loglik_entropia(n3.sum(axis=0)), rel=1e-13)
    assert l2 == pytest.approx(e8.loglik_entropia(n3), rel=1e-13)
    assert l2 >= l1
    prop = np.einsum("ij,jk->ijk", np.full((4, 4), 7.0), e3.P_REF)   # n_ijk ∝ p_jk: ordem 2 = ordem 1
    l1, l2 = e8.loglik(prop)
    assert l2 == pytest.approx(l1, rel=1e-13)


def test_convencoes_de_parametros():
    n3 = np.zeros((4, 4, 4))
    n3[0, 0, 0], n3[0, 0, 1] = 5, 1      # par (1,1): 2 sucessores
    n3[1, 0, 0] = 3                      # par (2,1): 1 sucessor
    n3[0, 1, 1], n3[0, 1, 0] = 2, 2      # par (1,2): 2 sucessores
    ks = e8.parametros(n3)
    # linhas de 1ª ordem: j=1 → {1, 2} (c=2), j=2 → {1, 2} (c=2); r_1 = 2, r_2 = 1
    assert ks["suporte_agregado"] == (2, 3)
    assert ks["celulas_positivas"] == (2, 2)
    assert ks["completa"] == (12, 48)


# ------------------------------------------------- 5. tamanho e poder do teste de ordem

def _cadeia(passos: int, rng: np.random.Generator, ordem2: bool) -> np.ndarray:
    """Cadeia de 1ª ordem (P_ref) ou de 2ª ordem (repete o nível anterior com prob. 0,5, senão P_ref)."""
    acum = np.cumsum(e3.P_REF, axis=1)
    x = np.empty(passos, dtype=np.int64)
    x[:2] = 1
    for t in range(2, passos):
        if ordem2 and rng.random() < 0.5:
            x[t] = x[t - 2]
        else:
            x[t] = 1 + int(np.searchsorted(acum[x[t - 1] - 1], rng.random(), side="right"))
    return x


@pytest.mark.parametrize("ordem2, esperado", [(False, "não rejeita"), (True, "rejeita")])
def test_teste_de_ordem_em_cadeias_simuladas(ordem2, esperado):
    x = _cadeia(20_000, np.random.default_rng(comum.SEMENTE), ordem2)
    s = _serie(range(x.size), range(x.size), x)
    n3 = e8.triplas([s])
    l1, l2 = e8.loglik(n3)
    k1, k2 = e8.parametros(n3)["suporte_agregado"]
    p = chi2.sf(2 * (l2 - l1), k2 - k1)
    assert (p < 1e-6) if esperado == "rejeita" else (p > 1e-3)


# ------------------------------------------------- 6. postos, bootstrap, Tabela 1, dados congelados

def test_postos_com_nan():
    v = np.array([[0.3, 0.1, np.nan, 0.2], [0.1, 0.4, 0.2, 0.3]])
    r = e8.postos(v)
    np.testing.assert_array_equal(r[0, [0, 1, 3]], [1, 3, 2])
    assert np.isnan(r[0, 2])
    np.testing.assert_array_equal(r[1], [4, 1, 3, 2])


def test_bootstrap_pi4_reprodutivel_e_no_intervalo():
    trechos = [np.array([1, 2, 3, 4] * 50)]
    a = e8.bootstrap_pi4(e3.P_REF, trechos, np.random.default_rng(comum.SEMENTE), n_sim=50)
    b = e8.bootstrap_pi4(e3.P_REF, trechos, np.random.default_rng(comum.SEMENTE), n_sim=50)
    np.testing.assert_array_equal(a, b)
    ok = ~np.isnan(a)
    assert ok.sum() >= 45 and ((a[ok] > 0) & (a[ok] < 1)).all()


def test_tabela1_aprovada():
    ver = pd.DataFrame(e8.verificar_tabela1())
    assert len(ver) == 3 and (ver["aprovado"] == "sim").all()


congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_etapa8_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    e1.main(destino=tmp_path / "r1", conferencia=tmp_path / "sem_registro")
    (tmp_path / "r2").mkdir()
    (tmp_path / "r2" / "e1_auditoria.csv").write_bytes((tmp_path / "r1" / "e1_auditoria.csv").read_bytes())
    r1 = e8.main(destino=tmp_path / "r1")
    e8.main(destino=tmp_path / "r2")
    assert r1["reprovadas"] == 0 and r1["elegiveis"] > 0
    novos = sorted(p.relative_to(tmp_path / "r2") for p in (tmp_path / "r2").rglob("*")
                   if p.is_file() and p.name != "e1_auditoria.csv")
    assert len(novos) == 17
    for rel in novos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
