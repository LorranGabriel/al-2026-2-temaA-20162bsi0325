# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes da Etapa 1 (duplicatas, contagens, conferência, reprodutibilidade)
"""Testes da Etapa 1 (critério R3), sem rede.

1. **Critério de duplicatas** (decisão A7) e montagem da série com ordinal
   semanal, inclusive na virada de um ano com SE 53.
2. **Série pequena com lacuna, construída à mão**: transições pelos três
   caminhos (C, numpy, trechos), lacunas e classificação dos pares.
3. **Canais 2 e 3**: sorteio reprodutível com ``default_rng(2026)``,
   conferência às cegas, proteção contra troca da amostra, totais anuais.
4. **Dados congelados** (pulados se não houver manifesto): todas as
   verificações aprovadas e saídas idênticas byte a byte em duas execuções.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import comum
from src import etapa1 as e1

CAL = comum.calendario_se()
SERRA, ESCOLHIDO = comum.GEOCODE_SERRA, comum.GEOCODE_ESCOLHIDO


def _linha(se: int, nivel: str = "1", versao: str = "2023-08-20", casos: str = "1", casprov: str = "") -> dict[str, str]:
    return {"data_iniSE": CAL[se].isoformat(), "SE": str(se), "nivel": nivel, "versao_modelo": versao,
            "municipio_nome": "X", "casos": casos, "casprov": casprov, "receptivo": "0", "transmissao": "0",
            "nivel_inc": "0"}


# ------------------------------------------------- 1. duplicatas e série

def test_duplicatas_identicas_mantem_uma():
    mantidas, descartadas = comum.deduplicar([_linha(201501), _linha(201501), _linha(201502)])
    assert [x["SE"] for x in mantidas] == ["201501", "201502"]
    assert descartadas == [{"SE": "201501", "versao_modelo": "2023-08-20", "criterio": "identica"}]


def test_duplicatas_divergentes_mantem_versao_mais_recente():
    antiga, nova = _linha(201501, "1", "2023-08-20"), _linha(201501, "3", "2024-01-12")
    mantidas, descartadas = comum.deduplicar([nova, antiga])
    assert mantidas == [nova]
    assert descartadas == [{"SE": "201501", "versao_modelo": "2023-08-20", "criterio": "versao_mais_antiga"}]


def test_duplicatas_divergentes_empatadas_sao_indecidiveis():
    with pytest.raises(comum.DuplicataIndecidivel):
        comum.deduplicar([_linha(201501, "1", "2024-01-12"), _linha(201501, "2", "2024-01-12")])


def test_versao_fora_do_formato_e_recusada():
    with pytest.raises(ValueError, match="AAAA-MM-DD"):
        comum.deduplicar([_linha(201501, versao="v2")])


def test_serie_ordenada_com_ordinal_continuo_na_virada_da_se53():
    s = comum.montar_serie([_linha(202101), _linha(202053), _linha(202052, nivel="")], 1, "X")
    assert s.dados["SE"].tolist() == [202052, 202053, 202101]
    assert np.diff(s.dados["ordinal"]).tolist() == [1, 1]
    assert s.dados["nivel"].tolist() == [0, 1, 1]  # nível vazio = 0 (sem nível)


# ------------------------------------------------- 2. série pequena com lacuna (à mão)

# Ordinais 0,1,2,5,6,9 (SE 201501-03, 06-07, 10); níveis 1,2,-,3,3,4.
# Pares: (0,1) válido 1→2; (1,2) sem nível; (2,5) lacuna; (5,6) válido 3→3; (6,9) lacuna.
# Semanas com nível: ordinais 0,1,5,6,9 → trechos {0,1},{5,6},{9} → N = 5 − 3 = 2.
SE_MAO = [201501, 201502, 201503, 201506, 201507, 201510]
NIVEL_MAO = ["1", "2", "", "3", "3", "4"]


def _serie_mao() -> comum.Serie:
    return comum.montar_serie([_linha(se, nv) for se, nv in zip(SE_MAO, NIVEL_MAO)], 1, "X")


def test_serie_com_lacuna_tres_caminhos():
    s = _serie_mao()
    o, nv = s.dados["ordinal"].to_numpy(), s.dados["nivel"].to_numpy()
    assert o.tolist() == [0, 1, 2, 5, 6, 9]
    assert e1.transicoes_por_trechos(o, nv) == 2
    assert e1.contabilidade_pares(o, nv) == {"pares": 5, "lacuna": 2, "sem_nivel": 1, "validos": 2}
    assert e1.lacunas(o, 10) == (4, 2)  # ausentes 3,4,7,8 em dois trechos
    linha, C, verif = e1.auditar_serie(s, 10, None, "h", "h")
    esperado = np.zeros((4, 4))
    esperado[0, 1] = esperado[2, 2] = 1
    assert np.array_equal(C, esperado)
    assert linha["transicoes_validas"] == 2 and linha["semanas_sem_nivel"] == 1
    assert (linha["semanas_ausentes"], linha["trechos_de_lacuna"]) == (4, 2)
    assert linha["elegivel"] == "nao"
    assert all(v["aprovado"] == "sim" for v in verif)


@pytest.mark.parametrize("pos, esperado", [([], 0), ([3], 1), ([1, 2, 3], 1), ([1, 3], 2), ([0, 1, 4, 5, 9], 3)])
def test_trechos(pos, esperado):
    assert e1.trechos(np.array(pos)) == esperado


def test_verificacao_reprova_discrepancia():
    v = e1._verificacao("x", 1, "a", "b", 573, 572)
    assert (v["discrepancia"], v["aprovado"]) == (1.0, "nao")


# ------------------------------------------------- 3. Canais 2 e 3

def _series_falsas() -> dict[int, comum.Serie]:
    ses = list(CAL)[:40]
    linhas = [_linha(se, "" if k % 4 == 0 else str(1 + k % 4), casos="2", casprov="1") for k, se in enumerate(ses)]
    return {g: comum.montar_serie(linhas, g, nome) for g, nome in ((SERRA, "Serra"), (ESCOLHIDO, "Vitória"))}


def test_sorteio_reprodutivel_sem_reposicao_e_so_semanas_com_nivel():
    series = _series_falsas()
    a, b = e1.sortear_canal2(series), e1.sortear_canal2(series)
    pd.testing.assert_frame_equal(a, b)
    for geo in (SERRA, ESCOLHIDO):
        sub = a[a["geocode"] == geo]
        assert len(sub) == e1.N_SORTEIO == sub["SE"].nunique()
        assert sub["SE"].is_monotonic_increasing
        assert (sub["nivel_congelado"] >= 1).all()


def test_canal2_pendente_sem_registro(tmp_path):
    conf = e1.conferir_canal2(e1.sortear_canal2(_series_falsas()), tmp_path / "nao_existe.csv")
    assert (conf["confere"] == "pendente").all()


def test_canal2_modelo_as_cegas_e_conferencia(tmp_path):
    series = _series_falsas()
    (c2, _) = e1.criar_modelos_conferencia(series, tmp_path)
    modelo = pd.read_csv(c2, dtype=str, keep_default_na=False)
    assert "nivel_congelado" not in modelo.columns  # conferência às cegas
    sorteio = e1.sortear_canal2(series)
    modelo.loc[0, "nivel_pagina"] = str(sorteio.loc[0, "nivel_congelado"])              # confere
    modelo.loc[1, "nivel_pagina"] = str(1 + sorteio.loc[1, "nivel_congelado"] % 4)      # diverge
    modelo.to_csv(c2, index=False)
    conf = e1.conferir_canal2(sorteio, c2)
    assert conf["confere"].tolist()[:3] == ["sim", "nao", "pendente"]
    assert e1.criar_modelos_conferencia(series, tmp_path) == []  # não sobrescreve
    modelo.loc[0, "SE"] = "209901"
    modelo.to_csv(c2, index=False)
    with pytest.raises(ValueError, match="diferem das sorteadas"):
        e1.conferir_canal2(sorteio, c2)


def test_canal2_nivel_invalido(tmp_path):
    series = _series_falsas()
    (c2, _) = e1.criar_modelos_conferencia(series, tmp_path)
    modelo = pd.read_csv(c2, dtype=str, keep_default_na=False)
    modelo.loc[0, "nivel_pagina"] = "5"
    modelo.to_csv(c2, index=False)
    with pytest.raises(ValueError, match="fora de 1..4"):
        e1.conferir_canal2(e1.sortear_canal2(series), c2)


def test_canal3(tmp_path):
    anual = e1.anual(_series_falsas()[SERRA])
    assert anual["casos_notificados_api"].tolist() == [80]  # 40 semanas de 2015 com 2 casos
    reg = tmp_path / "canal3.csv"
    assert e1.conferir_canal3(anual, reg)["situacao"].tolist() == ["pendente"]
    pd.DataFrame([{c: "" for c in e1.COLUNAS_CANAL3_MODELO}]).to_csv(reg, index=False)
    assert e1.conferir_canal3(anual, reg)["situacao"].tolist() == ["pendente"]
    linha = {c: "" for c in e1.COLUNAS_CANAL3_MODELO} | {"ano": "2015", "total_boletim": "1.600"}
    pd.DataFrame([linha]).to_csv(reg, index=False)
    conf = e1.conferir_canal3(anual, reg)
    assert conf["razao_notificados_boletim"].tolist() == [pytest.approx(0.05)]
    pd.DataFrame([linha | {"total_boletim": "1600.5"}]).to_csv(reg, index=False)
    with pytest.raises(ValueError, match="não é um inteiro"):
        e1.conferir_canal3(anual, reg)
    pd.DataFrame([linha | {"ano": "2014"}]).to_csv(reg, index=False)
    with pytest.raises(ValueError, match="fora do período"):
        e1.conferir_canal3(anual, reg)


# [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Canal 3 pelo total estadual
def test_anual_estado_soma_os_municipios():
    series = _series_falsas()
    es = e1.anual_estado(series)
    assert es["ano"].tolist() == [2015]
    assert es["municipios"].tolist() == [2]
    assert es["casos_notificados_api"].tolist() == [160]  # 2 municípios x 80
    assert es["casos_provaveis_api"].tolist() == [80]
# [/IA]


def test_fracao_nivel_alto_ignora_semanas_sem_nivel():
    s = comum.montar_serie([_linha(201501, "3"), _linha(201502, "1"), _linha(201503, "")], SERRA, "Serra")
    f = e1.fracao_nivel_alto({SERRA: s})
    assert f.loc[0, "2015"] == pytest.approx(0.5) and np.isnan(f.loc[0, "2016"])


# ------------------------------------------------- 4. dados congelados

congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_etapa1_aprova_todas_as_verificacoes_e_e_reprodutivel(tmp_path):
    r1 = e1.main(destino=tmp_path / "r1", conferencia=tmp_path / "sem_registro")
    e1.main(destino=tmp_path / "r2", conferencia=tmp_path / "sem_registro")
    assert r1["reprovadas"] == 0 and r1["municipios"] == 78
    aud = pd.read_csv(tmp_path / "r1" / "e1_auditoria.csv")
    soma = aud[[f"semanas_nivel_{k}" for k in comum.NIVEIS]].sum(axis=1) + aud["semanas_sem_nivel"]
    assert (soma == aud["semanas_observadas"]).all()
    arquivos = sorted(p.relative_to(tmp_path / "r1") for p in (tmp_path / "r1").rglob("*") if p.is_file())
    assert len(arquivos) == 16  # [IA] 2026-12-15: + e1_canal3_es_anual.csv
    for rel in arquivos:
        assert (tmp_path / "r1" / rel).read_bytes() == (tmp_path / "r2" / rel).read_bytes(), rel
# [/IA]
