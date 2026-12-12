# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 7 (treino/teste, previsões, Brier, logarítmica)
"""Testes da Etapa 7, sem rede.

1. **Separação treino/teste** numa série construída à mão que atravessa
   2022/2023, com lacuna: a transição de fronteira não entra em nenhum dos
   dois conjuntos; trocar os níveis do teste não altera P̂_treino.
2. **Pares do teste**: só origens em 2023+, alvos com nível, sem atravessar
   a semana ausente por engano (o alvo é ordinal + h).
3. **Pontuações em forma fechada**: previsão perfeita (BS = LS = 0),
   uniforme (BS = 3/4, LS = ln 4), probabilidade zero (piso 10⁻⁶);
   por semana × por contagens defasadas em previsões aleatórias.
4. **Previsão da cadeia**: C (``mk_matpow``) × h produtos vetor × matriz;
   e1 P^4 da Tabela 1.
5. **Bootstrap de blocos**: série constante dá IC degenerado.
6. **Dados congelados**: execução dupla, byte a byte.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import cbind, comum
from src import etapa3 as e3
from src import etapa7 as e7

SE = [202250, 202251, 202252, 202301, 202302, 202304, 202305, 202306]
ORD = [0, 1, 2, 3, 4, 6, 7, 8]       # 202303 ausente (lacuna)
NIV = [1, 2, 2, 3, 4, 4, 1, 1]


def _serie(se=SE, ordinal=ORD, nivel=NIV) -> comum.Serie:
    df = pd.DataFrame({"SE": np.array(se, dtype=np.int64), "ordinal": np.array(ordinal, dtype=np.int64),
                       "nivel": np.array(nivel, dtype=np.int64)})
    return comum.Serie(1, "X", df, len(se), ())


# ------------------------------------------------- 1. separação treino/teste

def test_treino_exclui_fronteira_e_lacuna():
    s = _serie()
    C = e7.contagens_treino(s)
    esperado = np.zeros((4, 4))
    esperado[0, 1] = esperado[1, 1] = 1                     # 1→2 e 2→2, ambos em 2022
    np.testing.assert_array_equal(C, esperado)
    o, nv, se = (np.array(x) for x in (ORD, NIV, SE))
    C_np, se_max = e7.contagens_por_pares(o, nv, se, se_max_chegada=e7.SE_FIM_TREINO)
    np.testing.assert_array_equal(C_np, esperado)
    assert se_max == 202252
    front, _ = e7.contagens_por_pares(o, nv, se, se_max_origem=e7.SE_FIM_TREINO, se_min_chegada=e7.SE_INICIO_TESTE)
    teste, _ = e7.contagens_por_pares(o, nv, se, se_min_origem=e7.SE_INICIO_TESTE)
    assert front.sum() == 1 and front[1, 2] == 1                    # 202252 (2) → 202301 (3)
    assert teste.sum() == 3                                          # 3→4; 4→1; 1→1 (lacuna corta 4→4)
    total, _ = cbind.count_transitions(nv, o)
    np.testing.assert_array_equal(total, C + front + teste)


def test_trocar_niveis_do_teste_nao_altera_treino():
    s = _serie(nivel=[1, 2, 1, 3, 4, 4, 1, 2])
    alt = e7.com_teste_alterado(s)
    assert alt.dados["nivel"].tolist() == [1, 2, 1, 2, 1, 1, 4, 3]
    np.testing.assert_array_equal(e7.contagens_treino(s), e7.contagens_treino(alt))


# ------------------------------------------------- 2. pares do teste

def test_pares_teste_respeitam_calendario():
    s = _serie()
    p1 = e7.pares_teste(s, 1)
    assert p1[["SE_origem", "SE_alvo", "x", "y"]].values.tolist() == [
        [202301, 202302, 3, 4], [202304, 202305, 4, 1], [202305, 202306, 1, 1]]
    p2 = e7.pares_teste(s, 2)            # 202301 + 2 cai na semana ausente (ordinal 5): sem par
    assert p2["SE_origem"].tolist() == [202302, 202304]
    assert p2["SE_alvo"].tolist() == [202304, 202306]


# ------------------------------------------------- 3. pontuações

def test_pontuacoes_formas_fechadas():
    y = np.array([1, 2, 3, 4])
    perfeita = e7.pontuar(np.eye(4)[y - 1], y)
    assert perfeita["brier"] == 0.0 and perfeita["log"] == 0.0 and perfeita["semanas_no_piso"] == 0
    unif = e7.pontuar(np.full((4, 4), 0.25), y)
    assert unif["brier"] == pytest.approx(0.75, abs=1e-15) and unif["log"] == pytest.approx(np.log(4), abs=1e-15)
    errada = e7.pontuar(np.eye(4)[[1, 0, 0, 0]], y)          # prob. 0 no observado em todas
    assert errada["brier"] == pytest.approx(2.0) and errada["semanas_no_piso"] == 4
    assert errada["log"] == pytest.approx(-np.log(1e-6)) and errada["parcela_piso_log"] == errada["log"]


def test_pontuacoes_por_semana_igual_por_contagens():
    rng = np.random.default_rng(comum.SEMENTE)
    F = rng.dirichlet(np.ones(4), size=4)
    F[2, 1] = 0.0
    F[2] /= F[2].sum()
    x, y = rng.integers(1, 5, size=300), rng.integers(1, 5, size=300)
    direta = e7.pontuar(F[x - 1], y)
    bs, ls = e7.pontuar_por_contagens(F, e7.contagens_defasadas(x, y))
    assert direta["brier"] == pytest.approx(bs, abs=1e-13) and direta["log"] == pytest.approx(ls, abs=1e-13)


# ------------------------------------------------- 4. previsão da cadeia

@pytest.mark.parametrize("h", [1, 4, 8, 13])
def test_cadeia_C_igual_numpy(h):
    P = e3.P_REF
    x = np.array([1, 2, 3, 4, 4, 1])
    np.testing.assert_allclose(e7.matriz_previsao("cadeia", P, None, h)[x - 1], e7.cadeia_numpy(P, x, h), atol=1e-14)


def test_matrizes_de_referencia():
    pi = np.array([0.4, 0.3, 0.2, 0.1])
    np.testing.assert_array_equal(e7.matriz_previsao("persistencia", e3.P_REF, pi, 8), np.eye(4))
    np.testing.assert_array_equal(e7.matriz_previsao("climatologia", e3.P_REF, pi, 8), np.tile(pi, (4, 1)))
    with pytest.raises(ValueError):
        e7.matriz_previsao("outro", e3.P_REF, pi, 1)


def test_tabela1_aprovada():
    ver = pd.DataFrame(e7.verificar_tabela1())
    assert len(ver) == 3 and (ver["aprovado"] == "sim").all()


# ------------------------------------------------- 5. bootstrap de blocos

def test_bootstrap_constante_e_reprodutivel():
    assert e7.bootstrap_blocos(np.full(40, -0.3), np.random.default_rng(1)) == pytest.approx((-0.3, -0.3))
    d = np.random.default_rng(2).normal(size=100)
    a = e7.bootstrap_blocos(d, np.random.default_rng(comum.SEMENTE))
    b = e7.bootstrap_blocos(d, np.random.default_rng(comum.SEMENTE))
    assert a == b and a[0] < d.mean() < a[1]


# ------------------------------------------------- 6. dados congelados

congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_etapa7_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    r1 = e7.main(destino=tmp_path / "r1")
    e7.main(destino=tmp_path / "r2")
    assert r1["reprovadas"] == 0
    pont = pd.read_csv(tmp_path / "r1" / "tabelas" / "e7_pontuacoes.csv")
    assert len(pont) == len(e7.MUNICIPIOS) * len(e7.HORIZONTES) * len(e7.METODOS)
    arquivos = sorted(p.relative_to(tmp_path / "r1") for p in (tmp_path / "r1").rglob("*") if p.is_file())
    assert len(arquivos) == 9
    for rel in arquivos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
