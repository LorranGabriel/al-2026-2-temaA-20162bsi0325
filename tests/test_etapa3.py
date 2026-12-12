# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 3 (π, potências, primitividade, ocupação)
"""Testes da Etapa 3, sem rede.

1. **Tabela 1** pelos três métodos e pelo laço Python do método das potências.
2. **Método das potências × |λ2|**: cadeia de dois estados, em que o número de
   iterações tem fórmula fechada, e taxa empírica em sequência geométrica.
3. **Primitividade** pelos três caminhos: P_ref (k = 2), cadeia de
   nascimento e morte com diagonal positiva (k = n − 1 = 3) e matriz periódica
   (não primitiva).
4. **Frequência empírica**: fronteiras dos trechos em série com lacuna e
   semana sem nível; π = r exatamente quando o trecho único começa e termina
   no mesmo nível.
5. **Simulação** reprodutível e com caso de resposta exata.
6. **Dados congelados** (pulados se não houver manifesto): todas as
   verificações aprovadas e saídas idênticas byte a byte em duas execuções.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import cbind, comum
from src import etapa1 as e1
from src import etapa3 as e3
from src import markov as ref


# ------------------------------------------------- 1. Tabela 1

@pytest.mark.parametrize("partida", list(e3.PARTIDAS))
def test_tabela1_potencias_C_e_python(partida):
    x0 = e3.PARTIDAS[partida]
    rc = cbind.power_method(e3.P_REF, x0, e3.TOL_POTENCIAS)
    x, it, difs = e3.potencias_python(e3.P_REF, x0)
    assert rc.convergiu and abs(rc.iteracoes - it) <= e3.TOL_ITERACOES
    assert np.max(np.abs(x - e3.PI_TABELA1)) < 1e-6
    assert np.max(np.abs(rc.pi - e3.PI_TABELA1)) < 1e-6
    assert difs[-1] < e3.TOL_POTENCIAS <= difs[-2]


def test_tabela1_verificacoes_da_etapa():
    assert all(v["aprovado"] == "sim" for v in e3.verificar_tabela1())


def test_potencias_python_sem_convergencia():
    periodica = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(RuntimeError):
        e3.potencias_python(periodica, np.array([1.0, 0.0]), max_iter=50)


# ------------------------------------------------- 2. iterações e |λ2|

def test_iteracoes_dois_estados_formula_fechada():
    a, b = 0.1, 0.3
    P = np.array([[1 - a, a], [b, 1 - b]])
    lam, pi2 = 1 - a - b, a / (a + b)
    # d_k = ||π(k) − π(k−1)||_1 = 2 π2 |λ|^(k−1) (1 − λ)  a partir de e1
    k_esperado = 1 + math.floor(math.log(e3.TOL_POTENCIAS / (2 * pi2 * (1 - lam))) / math.log(lam)) + 1
    r = cbind.power_method(P, np.array([1.0, 0.0]), e3.TOL_POTENCIAS)
    assert r.iteracoes == k_esperado == 52
    np.testing.assert_allclose(r.diferencas[:5], [2 * pi2 * (1 - lam) * lam ** (k - 1) for k in range(1, 6)],
                               rtol=1e-12)
    assert e3.taxa_empirica(r.diferencas) == pytest.approx(lam, rel=1e-5)  # d_K ~ 1e-12 tem erro relativo ~1e-4


def test_taxa_empirica_geometrica():
    d = 3.0 * 0.8 ** np.arange(1, 101)
    assert e3.taxa_empirica(d) == pytest.approx(0.8, rel=1e-12)


# ------------------------------------------------- 3. primitividade

def test_primitividade_tres_caminhos():
    nascimento_morte = np.array([[0.7, 0.3, 0, 0], [0.2, 0.5, 0.3, 0], [0, 0.2, 0.5, 0.3], [0, 0, 0.4, 0.6]])
    W = cbind.wielandt(4)
    for P, k in ((e3.P_REF, 2), (nascimento_morte, 3)):
        assert cbind.primitivity_index(P) == ref.indice_primitividade(P) == e3.menor_k_numerico(P, W) == k
    periodica = np.roll(np.eye(4), 1, axis=1)  # 1→2→3→4→1: irredutível, período 4
    assert cbind.primitivity_index(periodica) is None
    assert ref.indice_primitividade(periodica) is None
    assert e3.menor_k_numerico(periodica, W) is None


def test_analisar_matriz_pequena_aprova_tudo():
    a = e3.analisar("teste", e3.P_REF)
    assert all(v["aprovado"] == "sim" for v in a["verificacoes"])
    assert a["primitividade"]["menor_k_C_booleano"] == 2
    assert a["lambda2"] == pytest.approx(0.869971, abs=1e-6)  # Tabela 1
    assert set(a["estacionaria"]["metodo"]) == {"sistema linear", "autovetor de P̂ᵀ", "potências"}


# ------------------------------------------------- 4. frequência empírica

def _serie(ordinal: list[int], nivel: list[int], se: list[int] | None = None) -> comum.Serie:
    se = se if se is not None else [201501 + o for o in ordinal]
    df = pd.DataFrame({"SE": se, "ordinal": np.array(ordinal, dtype=np.int64),
                       "nivel": np.array(nivel, dtype=np.int64)})
    return comum.Serie(1, "X", df, len(ordinal), ())


def test_fronteiras_com_lacuna_e_semana_sem_nivel():
    s = _serie([0, 1, 2, 3, 5, 6, 9], [1, 2, 3, 0, 4, 4, 2])
    inicios, fins = e3.fronteiras(s)
    # trechos com nível: {0,1,2} (1 … 3), {5,6} (4 … 4); {9} sem transição é ignorado
    assert inicios.tolist() == [1, 0, 0, 1] and fins.tolist() == [0, 0, 1, 1]
    C, _ = ref.contar_transicoes(s.dados["nivel"].to_numpy(), s.dados["ordinal"].to_numpy())
    assert (C.sum(axis=1) - C.sum(axis=0)).tolist() == (inicios - fins).tolist()  # saída − entrada


def test_pi_igual_a_frequencia_quando_trecho_fecha_no_mesmo_nivel():
    niveis = [1, 1, 2, 3, 4, 4, 3, 2, 1]
    s = _serie(list(range(len(niveis))), niveis)
    C, _ = ref.contar_transicoes(np.array(niveis), np.arange(len(niveis)))
    P = cbind.estimate_P(C, 0.0)
    pi = cbind.stationary_solve(P)
    tab, verif = e3.analisar_ocupacao("teste", P, C, pi, [s], e3.ocupacao([s]))
    assert all(v["aprovado"] == "sim" for v in verif)
    np.testing.assert_allclose(tab["pi_menos_freq_origens"], 0.0, atol=1e-15)
    np.testing.assert_allclose(pi, 0.25, atol=1e-15)
    assert tab["freq_semanas"].tolist() == [3 / 9, 2 / 9, 2 / 9, 2 / 9]  # inclui a última semana


def test_ocupacao_anual_separa_anos_e_ignora_sem_nivel():
    s = _serie([0, 1, 2, 3], [4, 0, 1, 1], se=[201552, 201553, 201601, 201602])
    tab = e3.ocupacao_anual([s]).set_index("ano")
    assert tab.loc[2015].tolist() == [0, 0, 0, 1] and tab.loc[2016].tolist() == [2, 0, 0, 0]


# ------------------------------------------------- 5. simulação

def test_simulacao_reprodutivel_e_caso_exato():
    pi = np.full(4, 0.25)
    d1 = e3.simular_distancias(e3.P_REF, e3.PI_TABELA1, 52, 300, np.random.default_rng(comum.SEMENTE))
    d2 = e3.simular_distancias(e3.P_REF, e3.PI_TABELA1, 52, 300, np.random.default_rng(comum.SEMENTE))
    np.testing.assert_array_equal(d1, d2)
    assert ((d1 >= 0) & (d1 <= 2)).all()
    # P = I: o ano inteiro fica no estado inicial, f = e_x e ||e_x − π||_1 = 2(1 − 1/4)
    np.testing.assert_allclose(e3.simular_distancias(np.eye(4), pi, 52, 100, np.random.default_rng(1)), 1.5)


# ------------------------------------------------- 6. dados congelados

congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_etapa3_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    e1.main(destino=tmp_path / "r1", conferencia=tmp_path / "sem_registro")
    (tmp_path / "r2").mkdir()
    (tmp_path / "r2" / "e1_auditoria.csv").write_bytes((tmp_path / "r1" / "e1_auditoria.csv").read_bytes())
    r1 = e3.main(destino=tmp_path / "r1")
    e3.main(destino=tmp_path / "r2")
    assert r1["reprovadas"] == 0
    assert set(r1["menor_k"].values()) == {2}
    oc = pd.read_csv(tmp_path / "r1" / "tabelas" / "e3_ocupacao.csv")
    # Serra: trecho único que começa e termina no nível 2 (observado em 12/12/2026) → π = r
    serra = oc[oc["matriz"] == "serra"]
    assert serra["pi_menos_freq_origens"].abs().max() < 1e-12
    novos = sorted(p.relative_to(tmp_path / "r2") for p in (tmp_path / "r2").rglob("*")
                   if p.is_file() and p.name != "e1_auditoria.csv")
    assert len(novos) == 12
    for rel in novos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
