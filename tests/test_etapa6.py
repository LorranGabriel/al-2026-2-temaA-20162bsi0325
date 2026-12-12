# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 6 (cadeia absorvente, episódios, Neumann)
"""Testes da Etapa 6, sem rede.

1. **Fórmulas fechadas**: 1 transiente (T geométrica: E[T] = 1/(1 − q),
   Var = q/(1 − q)²) pela série de momentos; matriz 4×4 com B = NR calculado
   à mão (N = [[2, 1], [1, 3/2]], B = [[1/2, 1/2], [1/4, 3/4]]).
2. **Episódios** em trechos construídos à mão: início só em 1 → 2, fim na
   primeira visita a 1 ou 4, censura no fim do trecho, SE de início e fim.
3. **Intervalos**: Clopper–Pearson nos casos x = 0 e x = n (forma fechada) e
   contra ``binomtest``; bootstrap de anos degenerado com um só ano.
4. **Neumann**: N − S_K = Q^{K+1}N; Q nilpotente dá S_K = N exato; menor m
   com ||Q^m||_∞ < 1 igual a 2 quando uma linha de Q soma 1.
5. **Simulação × B** (propriedade forte de Markov): proporção de episódios
   terminados em 4 numa trajetória longa ≈ b_24.
6. **Tabela 1** e **dados congelados**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import cbind, comum
from src import etapa6 as e6

# P com transientes {2, 3} e B à mão (ver docstring do módulo de testes)
P_MAO = np.array([[0.50, 0.50, 0.00, 0.00],
                  [0.25, 0.25, 0.50, 0.00],
                  [0.00, 0.50, 0.00, 0.50],
                  [0.00, 0.00, 0.50, 0.50]])
N_MAO = np.array([[2.0, 1.0], [1.0, 1.5]])
B_MAO = np.array([[0.50, 0.50], [0.25, 0.75]])


def _trajetoria(P: np.ndarray, passos: int, rng: np.random.Generator, inicio: int = 1) -> np.ndarray:
    """Trajetória da cadeia (níveis 1..4) por inversão da acumulada de cada linha."""
    acum = np.cumsum(P, axis=1)
    u = rng.random(passos)
    x = np.empty(passos, dtype=np.int64)
    x[0] = inicio
    for k in range(1, passos):
        x[k] = 1 + int(np.searchsorted(acum[x[k - 1] - 1], u[k], side="right"))
    return x


# ------------------------------------------------- 1. fórmulas fechadas

@pytest.mark.parametrize("q", [0.0, 0.3, 0.9])
def test_momentos_geometrica(q):
    m1, var, _ = e6.momentos_por_serie(np.array([[q]]))
    assert m1[0] == pytest.approx(1.0 / (1.0 - q), rel=1e-12)
    assert var[0] == pytest.approx(q / (1.0 - q) ** 2, rel=1e-10, abs=1e-12)


def test_B_a_mao():
    c = cbind.absorbing_chain(P_MAO, e6.ABS_VERDE_VERMELHO)
    np.testing.assert_allclose(c["N"], N_MAO, atol=1e-14)
    np.testing.assert_allclose(c["B"], B_MAO, atol=1e-14)
    np.testing.assert_allclose(c["B"].sum(axis=1), 1.0, atol=1e-15)
    np.testing.assert_allclose(c["t"], N_MAO.sum(axis=1), atol=1e-14)


def test_momentos_serie_igual_formulas_de_N():
    a = cbind.absorbing_chain(P_MAO, e6.ABS_VERMELHO)
    m1, var, _ = e6.momentos_por_serie(a["Q"])
    np.testing.assert_allclose(m1, a["t"], rtol=1e-12)
    np.testing.assert_allclose(var, a["var"], rtol=1e-10)


# ------------------------------------------------- 2. episódios

def test_episodios_inicio_fim_censura():
    trechos = [np.array([1, 2, 3, 2, 4, 3, 1, 2, 1]),   # 1→2 em 1 (fim em 4) e em 7 (fim em 1)
               np.array([2, 2, 4]),                     # não entra em 2 vindo de 1: sem episódio
               np.array([1, 1, 2, 3, 3]),               # entra em 2 e não resolve: censurado
               np.array([3, 1, 2, 2, 2, 1])]            # fim em 1 depois de 3 semanas
    semanas = [np.arange(201501, 201510), np.arange(201601, 201604), np.arange(201701, 201706),
               np.arange(201801, 201807)]
    ep = e6.episodios(trechos, semanas)
    assert ep["trecho"].tolist() == [0, 0, 2, 3]
    assert ep["inicio"].tolist() == [1, 7, 2, 2]
    assert ep["fim"].tolist() == [4, 8, -1, 5]
    assert ep["desfecho"].tolist() == [4, 1, 0, 1]
    assert ep["duracao"].iloc[[0, 1, 3]].tolist() == [3, 1, 3] and np.isnan(ep["duracao"].iloc[2])
    assert ep["SE_inicio"].tolist() == [201502, 201508, 201703, 201803]
    assert ep["SE_fim"].iloc[[0, 1, 3]].tolist() == [201505, 201509, 201806] and np.isnan(ep["SE_fim"].iloc[2])


def test_episodios_vazio_tem_colunas():
    ep = e6.episodios([np.array([3, 4, 4])])
    assert ep.empty and list(ep.columns) == ["trecho", "inicio", "fim", "duracao", "desfecho"]


def test_resumo_censura_e_sem_episodios():
    ep = pd.DataFrame({"desfecho": [4, 1, 1, 0], "duracao": [3.0, 1.0, 2.0, np.nan]})
    r, cp = e6.resumir_episodios("x", ep, 0.4, 2.5)
    assert (r["episodios"], r["terminados_em_4"], r["censurados"]) == (3, 1, 1)
    assert r["proporcao_4"] == pytest.approx(1 / 3)
    assert r["proporcao_4_se_censurados_em_1"] == pytest.approx(1 / 4)
    assert r["proporcao_4_se_censurados_em_4"] == pytest.approx(2 / 4)
    assert r["duracao_media_observada"] == pytest.approx(2.0)
    assert cp == pytest.approx((r["ic95_clopper_pearson_inf"], r["ic95_clopper_pearson_sup"]), abs=1e-12)
    vazio, _ = e6.resumir_episodios("x", pd.DataFrame({"desfecho": [0], "duracao": [np.nan]}), 0.4)
    assert vazio["episodios"] == 0 and np.isnan(vazio["proporcao_4"])


# ------------------------------------------------- 3. intervalos

def test_clopper_pearson_casos_extremos():
    inf, sup = e6.intervalo_clopper_pearson(0, 10)
    assert inf == 0.0 and sup == pytest.approx(1 - 0.025 ** (1 / 10), rel=1e-12)
    inf, sup = e6.intervalo_clopper_pearson(10, 10)
    assert sup == 1.0 and inf == pytest.approx(0.025 ** (1 / 10), rel=1e-12)


@pytest.mark.parametrize("x, n", [(4, 12), (208, 783), (1, 1)])
def test_clopper_pearson_beta_igual_binomtest(x, n):
    from scipy.stats import binomtest
    ci = binomtest(x, n).proportion_ci(confidence_level=0.95, method="exact")
    assert e6.intervalo_clopper_pearson(x, n) == pytest.approx((ci.low, ci.high), abs=1e-12)


def test_bootstrap_um_ano_degenerado():
    ep = pd.DataFrame({"desfecho": [4, 1, 1, 4, 0], "SE_inicio": [202301, 202310, 202320, 202330, 202340]})
    tab = e6.episodios_por_ano(ep)
    assert tab[["ano", "episodios", "terminados_em_4"]].values.tolist() == [[2023, 4, 2]]
    assert e6.ic_bootstrap_anos(ep, np.random.default_rng(comum.SEMENTE)) == (0.5, 0.5)


# ------------------------------------------------- 4. Neumann

def test_resto_da_serie_e_Q_K1_N():
    Q = cbind.absorbing_split(P_MAO, e6.ABS_VERMELHO)[0]
    N = cbind.fundamental(Q)
    for K in (0, 1, 5, 30):
        S, _ = cbind.neumann_partial(Q, K)
        np.testing.assert_allclose(N - S, np.linalg.matrix_power(Q, K + 1) @ N, atol=1e-13)
    neu = e6.erros_neumann(Q, N, 60)
    assert (neu["erro_inf"] <= neu["cota"] + 1e-13).all()
    assert (np.diff(neu["erro_inf"]) <= 1e-13).all()                       # erro não cresce com K


def test_Q_nilpotente_soma_finita_exata():
    Q = np.array([[0.0, 0.5, 0.2], [0.0, 0.0, 0.7], [0.0, 0.0, 0.0]])
    N = cbind.fundamental(Q)
    S, qk = cbind.neumann_partial(Q, 2)
    np.testing.assert_allclose(S, N, atol=1e-15)
    assert qk > 0 and cbind.neumann_partial(Q, 3)[1] == 0.0


def test_menor_m_contracao():
    assert e6.menor_m_contracao(np.array([[0.5, 0.3], [0.2, 0.2]])) == 1
    assert e6.menor_m_contracao(np.array([[0.5, 0.5], [0.3, 0.3]])) == 2   # linha 1 soma 1 (como Vitória)
    assert e6.menor_m_contracao(np.array([[0.5, 0.5], [0.5, 0.5]]), m_max=20) is None


# ------------------------------------------------- 5. simulação × B

def test_episodios_simulados_reproduzem_b24():
    rng = np.random.default_rng(comum.SEMENTE)
    x = _trajetoria(P_MAO, 200_000, rng)
    ep = e6.episodios([x])
    completos = ep[ep["desfecho"] > 0]
    n, p = len(completos), float((completos["desfecho"] == 4).mean())
    assert n > 5000
    assert abs(p - B_MAO[0, 1]) < 4 * np.sqrt(B_MAO[0, 1] * (1 - B_MAO[0, 1]) / n)
    t2 = cbind.absorbing_chain(P_MAO, e6.ABS_VERDE_VERMELHO)["t"][0]
    assert completos["duracao"].mean() == pytest.approx(t2, rel=0.03)


def test_analisar_trajetoria_simulada_aprova_tudo():
    x = _trajetoria(P_MAO, 20_000, np.random.default_rng(comum.SEMENTE))
    C, _ = cbind.count_transitions(x, np.arange(x.size))
    a = e6.analisar("sim", C, [x])
    ver = pd.DataFrame(a["verificacoes"])
    assert (ver["aprovado"] == "sim").all(), ver.loc[ver["aprovado"] != "sim", "verificacao"].tolist()
    assert a["resumo_ep"]["episodios"] + a["resumo_ep"]["censurados"] == int(C[0, 1])


# ------------------------------------------------- 6. Tabela 1 e dados congelados

def test_tabela1_aprovada():
    ver = pd.DataFrame(e6.verificar_tabela1())
    assert len(ver) == 9 and (ver["aprovado"] == "sim").all()


congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_etapa6_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    r1 = e6.main(destino=tmp_path / "r1")
    e6.main(destino=tmp_path / "r2")
    assert r1["reprovadas"] == 0
    resumo = pd.read_csv(tmp_path / "r1" / "tabelas" / "e6_episodios_resumo.csv").set_index("matriz")
    assert (resumo["episodios"] + resumo["censurados"] > 0).all()
    B = pd.read_csv(tmp_path / "r1" / "tabelas" / "e6_B.csv")
    assert np.allclose(B.groupby(["matriz", "de"])["b_C"].sum(), 1.0, atol=1e-12)
    arquivos = sorted(p.relative_to(tmp_path / "r1") for p in (tmp_path / "r1").rglob("*") if p.is_file())
    assert len(arquivos) == 13
    for rel in arquivos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
