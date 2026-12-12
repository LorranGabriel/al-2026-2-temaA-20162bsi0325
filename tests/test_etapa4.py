# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 4 (espectro, meia-vida, P^52, decaimento, condicionamento)
"""Testes da Etapa 4, sem rede.

1. **Polinômio característico** por Faddeev–LeVerrier: caso 2×2 em forma
   fechada e P_ref (raízes = autovalores; c_{n−1} = −traço, c_0 = det).
2. **Autovalores complexos** em forma fechada: P = (I + C₃)/2, com C₃ a
   permutação cíclica de 3 estados, tem λ = 1 e λ = 1/4 ± i√3/4 (|λ| = 1/2,
   argumento π/3): meia-vida 1 semana e período 6 semanas.
3. **Curvas de decaimento** pelos dois caminhos, cota da Proposição 3,
   horizonte e taxa ajustada; Tabela 1.
4. **Condicionamento**: κ1(V) cresce quando dois autovalores se aproximam.
5. **Dados congelados** (pulados se não houver manifesto).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import cbind, comum
from src import etapa3 as e3
from src import etapa4 as e4
from src import markov as ref

P_CICLO = 0.5 * np.eye(3) + 0.5 * np.roll(np.eye(3), 1, axis=1)


# ------------------------------------------------- 1. polinômio característico

def test_faddeev_leverrier_2x2():
    a, b, c, d = 0.7, 0.3, 0.4, 0.6
    coef = e4.faddeev_leverrier(np.array([[a, b], [c, d]]))
    np.testing.assert_allclose(coef, [a * d - b * c, -(a + d), 1.0], atol=1e-15)


def test_faddeev_leverrier_pref():
    coef = e4.faddeev_leverrier(e3.P_REF)
    assert coef[3] == pytest.approx(-np.trace(e3.P_REF), abs=1e-14)
    assert coef[0] == pytest.approx(cbind.det(e3.P_REF), abs=1e-14)
    raizes = np.sort(np.roots(coef[::-1]).real)
    np.testing.assert_allclose(raizes, np.sort(e4.ESPECTRO_TABELA1), atol=1e-6)
    assert np.polyval(coef[::-1], 1.0) == pytest.approx(0.0, abs=1e-14)  # λ = 1 é raiz


def test_emparelhar_e_ordenar():
    a = np.array([1.0, 0.5 + 0.1j, 0.5 - 0.1j, 0.2])
    b = np.array([0.2, 0.5 - 0.1j, 1.0, 0.5 + 0.1j])
    pareado, d = e4.emparelhar(a, b)
    np.testing.assert_array_equal(pareado, a)
    assert d == 0.0
    assert e4.ordenar(b).tolist() == [2, 3, 1, 0]  # módulo decrescente; no empate, +i antes de −i


# ------------------------------------------------- 2. autovalores complexos

def test_ciclo_autovalores_complexos_em_forma_fechada():
    w, V, Vi = e4.diagonalizacao(P_CICLO)
    np.testing.assert_allclose(w, [1.0, 0.25 + 0.25j * math.sqrt(3), 0.25 - 0.25j * math.sqrt(3)], atol=1e-15)
    pi = cbind.stationary_solve(P_CICLO)
    np.testing.assert_allclose(pi, 1 / 3, atol=1e-15)
    lam2 = abs(w[1])
    assert lam2 == pytest.approx(0.5) and math.log(0.5) / math.log(lam2) == pytest.approx(1.0)
    assert 2 * math.pi / abs(np.angle(w[1])) == pytest.approx(6.0)
    # VΛ^52V⁻¹ é real até o arredondamento e coincide com os quadrados sucessivos
    P52 = (V * w ** 52) @ Vi
    assert np.max(np.abs(P52.imag)) < 1e-15
    np.testing.assert_allclose(P52.real, cbind.matpow(P_CICLO, 52)[0], atol=1e-15)


def test_ciclo_curvas_e_cota():
    pi = cbind.stationary_solve(P_CICLO)
    c, d = e4.curvas_distancia(P_CICLO, pi, 40)
    np.testing.assert_allclose(c, d, atol=1e-14)  # aritmética complexa: ~3e-15
    w, V, Vi = e4.diagonalizacao(P_CICLO)
    cota = e4.constantes_cota(V, Vi)[:, None] * 0.5 ** np.arange(41)[None, :]
    assert (c <= cota + 1e-15).all()
    # λ2^6 = λ3^6 = 2^{-6} (argumento π/3), logo e1 P^6 − π = 2^{-6}(e1 − π): em um período a
    # distância cai exatamente |λ2|^6, embora entre n = 0 e 6 oscile em torno da reta |λ2|^n
    assert c[0, 6] / c[0, 0] == pytest.approx(0.5 ** 6, rel=1e-12)


# ------------------------------------------------- 3. curvas, horizonte, taxa, Tabela 1

def test_curvas_pref_e_tabela1():
    pi = cbind.stationary_solve(e3.P_REF)
    c, d = e4.curvas_distancia(e3.P_REF, pi, 60)
    np.testing.assert_allclose(c, d, atol=1e-13)
    assert c[0, 20] == pytest.approx(e4.DIST_E1_P20_TABELA1, abs=1e-6)
    assert all(v["aprovado"] == "sim" for v in e4.verificar_tabela1())


def test_horizonte_e_taxa():
    curvas = np.array([2.0 * 0.8 ** np.arange(200), 1.0 * 0.8 ** np.arange(200)])
    assert e4.horizonte(curvas, 0.1) == math.ceil(math.log(0.05) / math.log(0.8) + 1e-12)
    assert e4.horizonte(curvas, 1e-300) is None
    assert e4.taxa_ajustada(curvas[0]) == pytest.approx(0.8, rel=1e-12)


def test_analisar_pref_aprova_tudo():
    a = e4.analisar("pref", e3.P_REF)
    assert all(v["aprovado"] == "sim" for v in a["verificacoes"])
    r = a["resumo"]
    assert r["produtos_matriciais_quadrados"] == 7 and not r["lambda2_complexo"]
    assert r["meia_vida_semanas"] == pytest.approx(e4.MEIA_VIDA_TABELA1, abs=1e-6)
    assert r["kappa1_V"] >= 1.0


# ------------------------------------------------- 4. condicionamento

@pytest.mark.parametrize("delta", [1e-2, 1e-4, 1e-6])
def test_kappa_cresce_quando_autovalores_se_aproximam(delta):
    # autovalores 1 e 1 + δ; autovetores (1, 0) e (1, δ)/||·||: quase paralelos
    A = np.array([[1.0, 1.0], [0.0, 1.0 + delta]])
    _, V, _ = ref.diagonalizar(A)
    assert ref.kappa1(V) >= 1.0 / delta


# ------------------------------------------------- 5. dados congelados

congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_etapa4_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    r1 = e4.main(destino=tmp_path / "r1")
    e4.main(destino=tmp_path / "r2")
    assert r1["reprovadas"] == 0
    resumo = pd.read_csv(tmp_path / "r1" / "tabelas" / "e4_resumo.csv").set_index("matriz")
    # observado em 12/12/2026: λ2 de Serra é complexo; Vitória tem a maior meia-vida das três
    assert bool(resumo.loc["serra", "lambda2_complexo"])
    assert resumo["meia_vida_semanas"].idxmax() == "vitoria"
    arquivos = sorted(p.relative_to(tmp_path / "r1") for p in (tmp_path / "r1").rglob("*") if p.is_file())
    assert len(arquivos) == 8
    for rel in arquivos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
