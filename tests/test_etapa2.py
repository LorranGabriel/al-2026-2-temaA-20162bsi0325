# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 2 (P̂, erros-padrão, Laplace, fluxos, reprodutibilidade)
"""Testes da Etapa 2, sem rede.

1. **Fórmulas** com valores calculáveis à mão: erro-padrão, limite superior
   para contagem zero, Laplace, movimentos por linha, rótulos da figura.
2. **Fluxo através de um corte**: igualdade exata para um único trecho e
   desigualdade |subidas − descidas| <= nº de trechos em séries aleatórias
   com lacunas (``default_rng(2026)``).
3. **Agregação do ES** e análise completa de uma matriz pequena.
4. **Dados congelados** (pulados se não houver manifesto): todas as
   verificações aprovadas, contagens de Serra iguais às observadas em
   12/12/2026 e saídas idênticas byte a byte em duas execuções.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import cbind, comum
from src import etapa1 as e1
from src import etapa2 as e2
from src import markov as ref

SERRA, ESCOLHIDO = comum.GEOCODE_SERRA, comum.GEOCODE_ESCOLHIDO


# ------------------------------------------------- 1. fórmulas

def test_erro_padrao():
    P = np.array([[0.5, 0.5], [0.0, 1.0]])
    ep = e2.erro_padrao(P, np.array([100.0, 7.0]))
    np.testing.assert_allclose(ep, [[0.05, 0.05], [0.0, 0.0]], rtol=0, atol=1e-15)


@pytest.mark.parametrize("n", [1, 39, 98, 308, 5276])
def test_limite_superior_zero(n):
    lim = float(e2.limite_superior_zero(np.array([float(n)]))[0])
    assert (1.0 - lim) ** n == pytest.approx(0.05, rel=1e-12)  # Pr(0 em n | p = lim) = 5%
    if n == 1:
        assert lim == pytest.approx(0.95)
    if n >= 98:
        assert lim == pytest.approx(3.0 / n, rel=0.02)  # "regra do três"


def test_laplace_meio():
    C = np.array([[3.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 5.0]])
    Pc, Pn = e2.estimar(C, 0.5)
    np.testing.assert_array_equal(Pc, Pn)
    assert Pc[0, 1] == pytest.approx(0.5 / (4 + 2))       # (0 + α) / (n_i + 4α)
    assert Pc[3, 3] == pytest.approx(5.5 / (5 + 2))
    assert (Pc > 0).all()


def test_movimentos():
    P = np.array([[0.9, 0.1, 0, 0], [0.2, 0.6, 0.2, 0], [0, 0.3, 0.3, 0.4], [0.5, 0, 0, 0.5]])
    m = e2.movimentos(P)
    np.testing.assert_allclose(m[["p_descer", "p_ficar", "p_subir"]].sum(axis=1), 1.0, atol=1e-15)
    np.testing.assert_allclose(m["p_descer"], [0, 0.2, 0.3, 0.5], atol=1e-15)
    np.testing.assert_allclose(m["salto_medio"], [0.1, 0.0, -0.3 + 0.4, -1.5], atol=1e-15)
    assert (e2.movimentos(np.eye(4))["salto_medio"] == 0).all()


@pytest.mark.parametrize("x, cima, esperado", [
    (0.0301061986948, True, "0,031"), (0.0301061986948, False, "0,030"), (0.03, True, "0,030"),
    (0.000568, True, "0,0006"), (0.00029, False, "0,0003"), (0.9448, False, "0,945"),
])
def test_rotulo_numero(x, cima, esperado):
    assert e2.rotulo_numero(x, para_cima=cima) == esperado


# ------------------------------------------------- 2. fluxo através de um corte

def test_fluxo_um_trecho_igualdade_exata():
    niveis = np.array([2, 1, 1, 3, 4, 4, 2, 1, 4])
    C, _ = ref.contar_transicoes(niveis, np.arange(niveis.size))
    f = e2.fluxos_corte(C)
    for k, (_, r) in enumerate(f.iterrows(), start=1):
        # num caminho, subidas − descidas = [termina acima do corte] − [começa acima do corte]
        assert r["diferenca"] == int(niveis[-1] > k) - int(niveis[0] > k)
    assert f["subidas"].tolist() == [2, 2, 2] and f["descidas"].tolist() == [2, 1, 1]


def test_fluxo_liquido_limitado_pelos_trechos():
    rng = np.random.default_rng(comum.SEMENTE)
    for _ in range(200):
        ordinal = np.cumsum(rng.choice([1, 1, 1, 1, 2, 3], size=120))
        niveis = rng.choice([0, 1, 2, 3, 4], size=120, p=[0.05, 0.4, 0.25, 0.1, 0.2])
        C, n = ref.contar_transicoes(niveis, ordinal)
        t = e1.trechos(ordinal[niveis >= 1])
        f = e2.fluxos_corte(C)
        assert (f["diferenca"].abs() <= t).all()
        assert n == (niveis >= 1).sum() - t  # identidade da Etapa 1 (Eq. E1.5)


# ------------------------------------------------- 3. agregação e análise

def _serie(geo: int, ordinal: list[int], nivel: list[int]) -> comum.Serie:
    df = pd.DataFrame({"ordinal": np.array(ordinal, dtype=np.int64), "nivel": np.array(nivel, dtype=np.int64)})
    return comum.Serie(geo, str(geo), df, len(ordinal), ())


def test_saltos_grandes_respeita_lacunas_e_semanas_sem_nivel():
    d = pd.DataFrame({"SE": [201501, 201502, 201503, 201504, 201506, 201507],
                      "ordinal": np.array([0, 1, 2, 3, 5, 6], dtype=np.int64),
                      "nivel": np.array([1, 4, 0, 4, 1, 3], dtype=np.int64)})
    tab = e2.saltos_grandes(comum.Serie(1, "X", d, 6, ()))
    # 1→4 válido; 4→0 e 0→4 sem nível; 4→1 atravessa a lacuna (SE 201505); 1→3 válido
    assert tab[["SE_t", "SE_t1", "de", "para", "salto"]].values.tolist() == [
        [201501, 201502, 1, 4, 3], [201506, 201507, 1, 3, 2]]
    C, _ = ref.contar_transicoes(d["nivel"].to_numpy(), d["ordinal"].to_numpy())
    assert len(tab) == sum(C[i, j] for i in range(4) for j in range(4) if abs(i - j) >= 2)


def test_contagens_es_e_soma_dos_municipios():
    series = {SERRA: _serie(SERRA, [0, 1, 2, 3], [1, 2, 2, 1]),
              ESCOLHIDO: _serie(ESCOLHIDO, [0, 1, 3, 4], [4, 4, 1, 1]),
              1: _serie(1, [0, 1, 2], [1, 0, 3])}
    c = e2.contagens(series)
    assert set(c) == set(e2.MATRIZES)
    np.testing.assert_array_equal(c["es"].C, c["serra"].C + c["vitoria"].C)  # município 1: nenhuma transição
    np.testing.assert_array_equal(c["es"].C, c["es"].C_numpy)
    assert (c["serra"].trechos, c["vitoria"].trechos, c["es"].trechos) == (1, 2, 5)
    assert c["es"].C.sum() == 3 + 2


def test_analisar_matriz_pequena():
    C = np.array([[8.0, 2.0, 0.0, 0.0], [1.0, 5.0, 1.0, 0.0], [0.0, 1.0, 2.0, 1.0], [0.0, 1.0, 0.0, 3.0]])
    cont = e2.Contagem(C, C.copy(), trechos=1)
    a = e2.analisar("teste", cont, int(C.sum()))
    assert all(v["aprovado"] == "sim" for v in a["verificacoes"])
    ent = pd.DataFrame(a["entradas"])
    zeros = ent[ent["n_ij"] == 0]
    assert len(zeros) == a["resumo"]["zeros"] == 6
    assert zeros["lim_sup_95_se_zero"].notna().all() and ent.loc[ent["n_ij"] > 0, "lim_sup_95_se_zero"].isna().all()
    linha4 = zeros[zeros["de"] == 4]
    np.testing.assert_allclose(linha4["p_alpha"], 0.5 / (4 + 2))  # (0 + α) / (n_4 + 4α)
    assert a["resumo"]["massa_inventada_max_linha"] == pytest.approx(2 * 0.5 / 6)
    assert a["resumo"]["dist_l1_pi_pi_alpha"] > 0
    # verificação da Etapa 1 reprovada se a soma não confere
    b = e2.analisar("teste", cont, int(C.sum()) + 1)
    assert [v["aprovado"] for v in b["verificacoes"]][0] == "nao"


def test_linha_sem_visitas_e_recusada():
    C = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    with pytest.raises(cbind.MarkovError):
        e2.analisar("teste", e2.Contagem(C, C, 1), 4)


def test_etapa1_ausente(tmp_path):
    with pytest.raises(FileNotFoundError):
        e2.transicoes_etapa1(tmp_path)


# ------------------------------------------------- 4. dados congelados

congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")

# Contagens de Serra observadas na execução de 12/12/2026 sobre os dados congelados (teste de regressão).
C_SERRA_OBSERVADA = [[291, 13, 3, 1], [9, 109, 9, 1], [1, 5, 27, 6], [7, 1, 0, 90]]


@congelados
def test_etapa2_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    e1.main(destino=tmp_path / "r1", conferencia=tmp_path / "sem_registro")
    (tmp_path / "r2").mkdir()
    (tmp_path / "r2" / "e1_auditoria.csv").write_bytes((tmp_path / "r1" / "e1_auditoria.csv").read_bytes())
    r1 = e2.main(destino=tmp_path / "r1")
    e2.main(destino=tmp_path / "r2")
    assert r1["reprovadas"] == 0
    m = pd.read_csv(tmp_path / "r1" / "tabelas" / "e2_matrizes.csv")
    serra = m[m["matriz"] == "serra"].pivot(index="de", columns="para", values="n_ij").to_numpy()
    assert serra.tolist() == C_SERRA_OBSERVADA
    resumo = pd.read_csv(tmp_path / "r1" / "tabelas" / "e2_resumo.csv").set_index("matriz")
    saltos = pd.read_csv(tmp_path / "r1" / "tabelas" / "e2_saltos_grandes.csv")
    assert len(saltos[saltos["matriz"] == "serra"]) == sum(C_SERRA_OBSERVADA[i][j] for i in range(4) for j in range(4)
                                                             if abs(i - j) >= 2)
    assert resumo.loc["es", "transicoes"] == pd.read_csv(tmp_path / "r1" / "e1_auditoria.csv")["transicoes_validas"].sum()
    novos = sorted(p.relative_to(tmp_path / "r2") for p in (tmp_path / "r2").rglob("*")
                   if p.is_file() and p.name != "e1_auditoria.csv")
    assert len(novos) == 9
    for rel in novos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
