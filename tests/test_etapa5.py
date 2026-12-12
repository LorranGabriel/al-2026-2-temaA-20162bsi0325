# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 5 (corridas, geométrica, primeira passagem, Kac, Kemeny)
"""Testes da Etapa 5, sem rede.

1. **Corridas e passagens** em séries construídas à mão, com lacuna, semana
   sem nível e censura no início e no fim.
2. **Identidade da permanência**: sem corridas censuradas, a média das
   durações é exatamente 1/(1 − p̂_ii).
3. **Qui-quadrado**: classes cobrem 1..∞ com esperado >= 5; caso com X² = 0.
4. **Simulação × teoria**: em uma trajetória longa de P_ref, as funções
   empíricas reproduzem 1/(1 − p_11) e m14 da Tabela 1 (segundo caminho,
   independente dos sistemas lineares).
5. **Tabela 1** e **dados congelados**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import cbind, comum
from src import etapa3 as e3
from src import etapa5 as e5
from src import markov as ref


def _serie(ordinal: list[int], nivel: list[int]) -> comum.Serie:
    df = pd.DataFrame({"SE": [201501 + o for o in ordinal], "ordinal": np.array(ordinal, dtype=np.int64),
                       "nivel": np.array(nivel, dtype=np.int64)})
    return comum.Serie(1, "X", df, len(ordinal), ())


# ------------------------------------------------- 1. corridas e passagens

def test_trechos_com_lacuna_e_sem_nivel():
    t = e5.trechos_niveis(_serie([0, 1, 2, 3, 5, 6, 9], [1, 1, 2, 0, 4, 4, 2]))
    assert [x.tolist() for x in t] == [[1, 1, 2], [4, 4], [2]]


def test_corridas_e_censura():
    niv, dur, ci, cf = e5.corridas(np.array([2, 2, 1, 1, 1, 3, 2, 2]))
    assert niv.tolist() == [2, 1, 3, 2] and dur.tolist() == [2, 3, 1, 2]
    assert ci.tolist() == [True, False, False, False] and cf.tolist() == [False, False, False, True]
    niv, dur, ci, cf = e5.corridas(np.array([4]))
    assert dur.tolist() == [1] and ci.tolist() == [True] and cf.tolist() == [True]


def test_passagens_com_censura():
    nv = np.array([1, 2, 4, 1, 1, 3])
    T, c = e5.passagens(nv, 1, 4)
    assert T.tolist() == [2] and c == 2       # partidas nas semanas 3 e 4 não chegam a 4 no trecho
    T, c = e5.passagens(nv, 4, 1)
    assert T.tolist() == [1] and c == 0


def test_estatisticas_contabilidade():
    trechos = [np.array([2, 2, 1, 1, 1, 3, 2, 2]), np.array([4, 4, 1])]
    e = e5.estatisticas(trechos)
    assert e.completas[1].tolist() == [3] and e.censuradas[1] == 1      # [1] no fim do 2º trecho
    assert e.completas[2].tolist() == [] and e.censuradas[2] == 2
    assert e.semanas == {1: 4, 2: 4, 3: 1, 4: 2}
    assert e.saidas == {1: 1, 2: 1, 3: 1, 4: 1}
    C = sum(ref.contar_transicoes(t, np.arange(t.size))[0] for t in trechos)
    assert all(e.saidas[k] == C[k - 1].sum() - C[k - 1, k - 1] for k in comum.NIVEIS)


# ------------------------------------------------- 2. identidade da permanência

def test_media_sem_censura_igual_a_emv_geometrica():
    nv = np.array([2, 1, 1, 1, 2, 1, 2, 2, 1, 1, 1, 1, 1, 2])  # corridas de 1 completas: 3, 1, 5
    C, _ = ref.contar_transicoes(nv, np.arange(nv.size))
    P = cbind.estimate_P(C + np.eye(4) * (C.sum(axis=1) == 0)[:, None], 0.0)  # linhas 3 e 4 não visitadas
    e = e5.estatisticas([nv])
    assert e.censuradas[1] == 0 and e.completas[1].tolist() == [3, 1, 5]
    assert e.completas[1].mean() == pytest.approx(1.0 / (1.0 - P[0, 0]), abs=1e-14)


# ------------------------------------------------- 3. qui-quadrado

@pytest.mark.parametrize("n, p", [(566, 0.8927), (100, 0.5), (40, 0.95)])
def test_classes_cobrem_tudo_com_esperado_minimo(n, p):
    classes = e5.classes_qui_quadrado(n, p)
    assert classes[0][0] == 1 and classes[-1][1] == 0
    assert all(classes[k + 1][0] == classes[k][1] + 1 for k in range(len(classes) - 1))
    esp = e5.esperados_geometrica(n, p, classes)
    assert esp.sum() == pytest.approx(n, rel=1e-12)
    assert len(classes) == 1 or esp.min() >= e5.MIN_ESPERADO


def test_qui_quadrado_zero_quando_observado_igual_ao_esperado():
    assert e5.qui_quadrado(np.array([1, 1, 2, 3]), 0.5, [(1, 1), (2, 0)]) == 0.0


# ------------------------------------------------- 4. simulação × teoria

def test_simulacao_reproduz_permanencia_e_m14_de_pref():
    # 200 trechos de 5.000 semanas (10⁶ semanas): partidas da mesma excursão são correlacionadas e uma
    # excursão de L semanas pesa ~L² na média; com 10⁵ semanas a média de T14 variou de 47 a 52 entre
    # sementes, com 10⁶ ficou entre 46,2 e 47,3. A censura no fim dos trechos atinge ~1% das partidas.
    rng = np.random.default_rng(comum.SEMENTE)
    trechos = [r[0] for r in e5.simular_trechos(e3.P_REF, [np.array([1] * 5000)], 200, rng)]
    assert all(set(np.unique(t)) <= {1, 2, 3, 4} and t[0] == 1 for t in trechos)
    e = e5.estatisticas(trechos)
    assert e.completas[1].mean() == pytest.approx(1 / (1 - 0.90), rel=0.03)
    assert e.passagens[(1, 4)].mean() == pytest.approx(e5.M_TABELA1[(1, 4)], rel=0.05)
    assert e.passagens[(4, 1)].mean() == pytest.approx(e5.M_TABELA1[(4, 1)], rel=0.05)


def test_simulacao_reprodutivel_e_identidade():
    trechos = [np.array([2, 1, 1, 4]), np.array([3] * 7)]
    a = e5.simular_trechos(e3.P_REF, trechos, 5, np.random.default_rng(1))
    b = e5.simular_trechos(e3.P_REF, trechos, 5, np.random.default_rng(1))
    assert all(np.array_equal(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))
    assert all(r[0].size == 4 and r[1].size == 7 and r[0][0] == 2 and r[1][0] == 3 for r in a)
    fixos = e5.simular_trechos(np.eye(4), trechos, 3, np.random.default_rng(1))
    assert all(r[1].tolist() == [3] * 7 for r in fixos)


def test_analisar_trechos_simulados_de_pref():
    rng = np.random.default_rng(comum.SEMENTE)
    trechos = e5.simular_trechos(e3.P_REF, [np.array([1] * 3000)], 1, rng)[0]
    C = sum(ref.contar_transicoes(t, np.arange(t.size))[0] for t in trechos)
    a = e5.analisar("pref simulada", C, trechos, np.random.default_rng(comum.SEMENTE))
    assert all(v["aprovado"] == "sim" for v in a["verificacoes"])
    assert a["teste"]["aplicavel"]


def test_tabela1():
    assert all(v["aprovado"] == "sim" for v in e5.verificar_tabela1())


# ------------------------------------------------- 5. dados congelados

congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_etapa5_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    r1 = e5.main(destino=tmp_path / "r1")
    e5.main(destino=tmp_path / "r2")
    assert r1["reprovadas"] == 0
    teste = pd.read_csv(tmp_path / "r1" / "tabelas" / "e5_qui_quadrado_nivel4.csv").set_index("matriz")
    assert bool(teste.loc["es", "aplicavel"]) and not bool(teste.loc["serra", "aplicavel"])
    arquivos = sorted(p.relative_to(tmp_path / "r1") for p in (tmp_path / "r1").rglob("*") if p.is_file())
    assert len(arquivos) == 9
    for rel in arquivos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
