# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – testes de src/comum.py e src/download.py (item 2), sem rede
"""Testes da aquisição e do congelamento dos dados (item 2). Nenhum acessa a rede.

Grupos:

1. **Calendário epidemiológico** (``src.comum``): 52/53 semanas, início da
   SE 1 para cada dia da semana de 1º de janeiro, 574 SE em 2015–2025.
2. **Leitura e validação** do CSV do ``alertcity``, da lista de municípios e
   do agregado do Censo, inclusive o "erro silencioso" da API (HTTP 200 com
   CSV só de cabeçalho).
3. **Auditoria**: lacunas, duplicatas idênticas e divergentes, níveis
   inválidos, ``data_iniSE`` fora do calendário.
4. **Requisições**: novas tentativas, ``Retry-After``, erros definitivos e
   pausa entre requisições, com sessão e relógio simulados.
5. **Execução completa simulada**: manifesto legível por ``run_all.py``,
   hashes, tudo ou nada e recusa de segunda execução.
6. **Dados congelados** (pulados se ``data/MANIFEST.txt`` não existe):
   hashes conferem, calendário confere com ``data_iniSE`` do InfoDengue e a
   auditoria gravada é reproduzida a partir dos arquivos.
"""

from __future__ import annotations

import json
from datetime import date

import pytest
import requests

import run_all
from src import comum
from src import download as d

CABECALHO = "data_iniSE,SE,casos,nivel,id,versao_modelo,municipio_nome,notif_accum_year"


def _csv(*linhas: str) -> bytes:
    return ("\n".join([CABECALHO, *linhas]) + "\n").encode("utf-8")


def _linha(se: int, nivel: str = "1", versao: str = "2023-08-20", nome: str = "Serra",
           inicio: str | None = None, casos: int = 1) -> str:
    inicio = inicio if inicio is not None else comum.calendario_se(se // 100, se // 100)[se].isoformat()
    return f"{inicio},{se},{casos},{nivel},{se}0,{versao},{nome},0"


def _silencioso(s: float) -> None:
    """Substitui time.sleep nos testes."""


# ------------------------------------------------- 1. calendário epidemiológico

def test_calendario_2015_2025_tem_574_semanas_e_se53_em_2020_e_2025():
    cal = comum.calendario_se(2015, 2025)
    assert len(cal) == 574
    assert {a for a in range(2015, 2026) if comum.semanas_no_ano(a) == 53} == {2020, 2025}
    ses = list(cal)
    assert ses == sorted(ses)
    assert (ses[0], cal[ses[0]]) == (201501, date(2015, 1, 4))
    assert (ses[-1], cal[ses[-1]]) == (202553, date(2025, 12, 28))
    datas = list(cal.values())
    assert all((b - a).days == 7 for a, b in zip(datas, datas[1:]))


@pytest.mark.parametrize("ano, inicio", [
    (2017, date(2017, 1, 1)),    # 1º/jan domingo: começa no próprio dia
    (2019, date(2018, 12, 30)),  # terça: domingo anterior
    (2020, date(2019, 12, 29)),  # quarta: domingo anterior (4 dias no ano novo)
    (2015, date(2015, 1, 4)),    # quinta: domingo seguinte (só 3 dias no ano novo)
    (2022, date(2022, 1, 2)),    # sábado: domingo seguinte
])
def test_inicio_da_se1(ano, inicio):
    assert comum.inicio_ano_epidemiologico(ano) == inicio
    assert inicio.weekday() == 6  # domingo


def test_normalizar_nome_ignora_acentos_caixa_e_espacos():
    assert comum.normalizar_nome("Atílio  Vivácqua") == comum.normalizar_nome("ATILIO VIVACQUA")
    assert comum.normalizar_nome("Vitória") != comum.normalizar_nome("Serra")


# ------------------------------------------------- 2. leitura e validação

def test_csv_valido_e_aceito_na_ordem_recebida():
    linhas = d.validar_alertcity(_csv(_linha(202402), _linha(202401)), 2024, 2024)
    assert [r["SE"] for r in linhas] == ["202402", "202401"]


@pytest.mark.parametrize("conteudo, trecho", [
    (_csv(), "só com cabeçalho"),                                    # erro silencioso da API
    (b"", "vazio"),
    (b"\xff\xfe" + _csv(_linha(202401)), "UTF-8"),
    (b"SE,nivel\n202401,1\n", "colunas ausentes"),
    (_csv(_linha(202401) + ",extra"), "campos"),
    (_csv(_linha(201453, inicio="2014-12-28")), "fora do formato"),  # ano fora do período
    (_csv(_linha(202401).replace("202401", "202454", 1)), "fora do formato"),
    (_csv(_linha(202401), _linha(202402, nome="Vitória")), "inconsistente"),
])
def test_csv_invalido_e_rejeitado(conteudo, trecho):
    with pytest.raises(d.RespostaInvalida, match=trecho):
        d.validar_alertcity(conteudo, 2024, 2024)


def _municipios_falsos(n: int = d.N_MUNICIPIOS_ES) -> list[dict[str, object]]:
    return [{"id": 3_200_001 + i, "nome": f"Município {i}"} for i in range(n)]


def _censo_falso(ids: list[int]) -> list[dict[str, object]]:
    series = [{"localidade": {"id": str(g), "nivel": {"id": "N6", "nome": "Município"}, "nome": f"M{g} - ES"},
               "serie": {"2022": "1000"}} for g in ids]
    return [{"id": "93", "variavel": "População residente", "unidade": "Pessoas",
             "resultados": [{"classificacoes": [], "series": series}]}]


def test_validar_municipios():
    pares = d.validar_municipios(json.dumps(list(reversed(_municipios_falsos()))).encode())
    assert len(pares) == 78 and pares == sorted(pares)
    with pytest.raises(d.RespostaInvalida, match="esperados 78"):
        d.validar_municipios(json.dumps(_municipios_falsos(77)).encode())
    repetido = _municipios_falsos()
    repetido[1]["id"] = repetido[0]["id"]
    with pytest.raises(d.RespostaInvalida, match="repetidos"):
        d.validar_municipios(json.dumps(repetido).encode())
    fora = _municipios_falsos()
    fora[0]["id"] = 3_304_557  # Rio de Janeiro
    with pytest.raises(d.RespostaInvalida, match="fora do ES"):
        d.validar_municipios(json.dumps(fora).encode())
    with pytest.raises(d.RespostaInvalida, match="ilegível"):
        d.validar_municipios(b"<html>erro</html>")


def test_validar_censo():
    ids = [m["id"] for m in _municipios_falsos()]
    pop = d.validar_censo(json.dumps(_censo_falso(ids)).encode(), ids)
    assert pop == {g: 1000 for g in ids}
    with pytest.raises(d.RespostaInvalida, match="diferem"):
        d.validar_censo(json.dumps(_censo_falso(ids[:-1])).encode(), ids)
    outra = _censo_falso(ids)
    outra[0]["id"] = "5936"
    with pytest.raises(d.RespostaInvalida, match="variável"):
        d.validar_censo(json.dumps(outra).encode(), ids)


# ------------------------------------------------- 3. auditoria

def test_auditoria_detecta_lacunas_duplicatas_niveis_e_datas():
    linhas = d.validar_alertcity(_csv(
        _linha(202401, "1"), _linha(202401, "1"),                       # duplicata idêntica
        _linha(202402, "2"), _linha(202402, "3", versao="2024-01-12"),  # duplicata divergente
        _linha(202404, ""),                                             # nível ausente
        _linha(202405, "4", inicio="2024-02-01"),                       # data_iniSE fora do calendário
    ), 2024, 2024)
    aud, dup = d.auditar_alertcity(linhas, comum.calendario_se(2024, 2024), 3205002, "Serra")
    assert aud["linhas"] == 6
    assert aud["semanas_esperadas"] == 52
    assert aud["semanas_distintas"] == 4
    assert aud["semanas_ausentes"] == 48
    assert aud["se_fora_calendario"] == 0
    assert (aud["se_duplicadas"], aud["duplicatas_identicas"], aud["duplicatas_divergentes"]) == (2, 1, 1)
    assert aud["data_iniSE_divergente"] == 1
    assert [aud[f"nivel_{k}"] for k in (1, 2, 3, 4)] == [2, 1, 1, 1]
    assert aud["nivel_invalido"] == 1
    assert (aud["versoes_modelo"], aud["versao_min"], aud["versao_max"]) == (2, "2023-08-20", "2024-01-12")
    assert aud["nome_confere"] == "sim"
    assert dup == [{"geocode": 3205002, "SE": 202401, "ocorrencias": 2, "classificacao": "identica"},
                   {"geocode": 3205002, "SE": 202402, "ocorrencias": 2, "classificacao": "divergente"}]
    assert set(aud) == set(d.COLUNAS_AUDITORIA)


def test_auditoria_soma_dos_niveis_e_o_total_de_linhas():
    linhas = d.validar_alertcity(_csv(*(_linha(202400 + s, str(1 + s % 4)) for s in range(1, 53))), 2024, 2024)
    aud, dup = d.auditar_alertcity(linhas, comum.calendario_se(2024, 2024), 3205002, "Serra")
    assert sum(aud[f"nivel_{k}"] for k in (1, 2, 3, 4)) + aud["nivel_invalido"] == aud["linhas"] == 52
    assert aud["semanas_ausentes"] == 0 and dup == []


# ------------------------------------------------- 4. requisições

class RespostaFalsa:
    def __init__(self, status: int = 200, conteudo: bytes = b"", url: str = "https://exemplo.invalid/x",
                 headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self.content = conteudo
        self.url = url
        self.headers = headers or {}


class SessaoRoteiro:
    """Devolve, em ordem, as respostas (ou levanta as exceções) de um roteiro."""

    def __init__(self, *roteiro: object) -> None:
        self.roteiro = list(roteiro)
        self.chamadas: list[tuple[str, object]] = []

    def get(self, url, params=None, timeout=None):
        self.chamadas.append((url, params))
        item = self.roteiro.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _obter(sessao, dormidas):
    return d.obter(sessao, "https://exemplo.invalid/x", None, lambda b: d.validar_alertcity(b, 2024, 2024),
                   pausador=d.Pausador(0.0, dormir=_silencioso), registro=d.Registro(ecoar=False),
                   dormir=dormidas.append)


VALIDO = RespostaFalsa(200, _csv(_linha(202401)))


def test_obter_repete_apos_5xx_e_conta_tentativas():
    dormidas = []
    sessao = SessaoRoteiro(RespostaFalsa(503), VALIDO)
    obtido, linhas = _obter(sessao, dormidas)
    assert obtido.tentativas == 2 and len(linhas) == 1 and dormidas == [2.0]
    assert obtido.conteudo == VALIDO.content and obtido.http_status == 200


def test_obter_respeita_retry_after():
    dormidas = []
    _obter(SessaoRoteiro(RespostaFalsa(429, headers={"Retry-After": "7"}), VALIDO), dormidas)
    assert dormidas == [7.0]


def test_obter_repete_apos_erro_de_rede():
    dormidas = []
    obtido, _ = _obter(SessaoRoteiro(requests.ConnectTimeout("tempo esgotado"), VALIDO), dormidas)
    assert obtido.tentativas == 2


def test_obter_nao_repete_erro_do_cliente():
    sessao, dormidas = SessaoRoteiro(RespostaFalsa(404)), []
    with pytest.raises(d.FalhaDownload, match="HTTP 404"):
        _obter(sessao, dormidas)
    assert len(sessao.chamadas) == 1 and dormidas == []


def test_obter_nao_repete_erro_definitivo_do_requests():
    sessao = SessaoRoteiro(requests.TooManyRedirects("laço"))
    with pytest.raises(d.FalhaDownload, match="TooManyRedirects"):
        _obter(sessao, [])
    assert len(sessao.chamadas) == 1


def test_obter_esgota_tentativas_com_csv_so_de_cabecalho():
    sessao, dormidas = SessaoRoteiro(*[RespostaFalsa(200, _csv())] * 4), []
    with pytest.raises(d.FalhaDownload, match="só com cabeçalho"):
        _obter(sessao, dormidas)
    assert len(sessao.chamadas) == 4 and dormidas == [2.0, 4.0, 8.0]


def test_pausador_garante_intervalo_minimo():
    relogio, dormidas = [0.0], []

    def dormir(s):
        dormidas.append(s)
        relogio[0] += s

    p = d.Pausador(1.0, dormir=dormir, relogio=lambda: relogio[0])
    p.esperar()
    assert dormidas == []                  # primeira requisição não espera
    p.marcar()
    relogio[0] += 0.3
    p.esperar()
    assert dormidas == [pytest.approx(0.7)]
    p.marcar()
    relogio[0] += 5.0
    p.esperar()
    assert len(dormidas) == 1              # intervalo já cumprido


# ------------------------------------------------- 5. TSV e execução simulada

def test_manifesto_e_lido_por_run_all(tmp_path):
    caminho = tmp_path / "MANIFEST.txt"
    regs = [{c: f"{c}{i}" for c in d.COLUNAS_MANIFESTO} for i in range(3)]
    regs[0]["geocode"] = None
    d.escrever_tsv(caminho, d.COLUNAS_MANIFESTO, regs, ["comentário"])
    lidos = run_all.ler_manifesto(caminho)
    assert [r["sha256"] for r in lidos] == ["sha2560", "sha2561", "sha2562"]
    assert lidos[0]["geocode"] == "-"


def test_tsv_recusa_tab_em_campo(tmp_path):
    with pytest.raises(ValueError, match="TAB"):
        d.escrever_tsv(tmp_path / "x.tsv", ("a",), [{"a": "x\ty"}])


class SessaoSimulada:
    """Imita as três APIs; ``falhar`` = geocódigo que sempre volta só com cabeçalho."""

    def __init__(self, falhar: int | None = None) -> None:
        self.falhar = falhar
        self.municipios = _municipios_falsos()
        self.chamadas: list[tuple[str, object]] = []

    def get(self, url, params=None, timeout=None):
        self.chamadas.append((url, params))
        if url == d.URL_IBGE_MUNICIPIOS:
            return RespostaFalsa(200, json.dumps(self.municipios).encode(), url)
        if url == d.URL_IBGE_CENSO:
            return RespostaFalsa(200, json.dumps(_censo_falso([m["id"] for m in self.municipios])).encode(), url)
        if url == d.URL_ALERTCITY:
            geo = int(params["geocode"])
            nome = next(m["nome"] for m in self.municipios if m["id"] == geo)
            corpo = _csv() if geo == self.falhar else _csv(
                _linha(202403, "2", nome=nome), _linha(202402, nome=nome), _linha(202401, nome=nome))
            return RespostaFalsa(200, corpo, f"{url}?geocode={geo}")
        return RespostaFalsa(404, b"", url)


@pytest.fixture
def raiz_vazia(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / ".gitkeep").write_text("")
    return tmp_path


def _executar(raiz, sessao):
    return d.executar(raiz, sessao, pausa=0.0, dormir=_silencioso, registro=d.Registro(ecoar=False),
                      ano_inicio=2024, ano_fim=2024)


def test_execucao_completa_congela_tudo_com_manifesto_valido(raiz_vazia):
    manifesto = _executar(raiz_vazia, SessaoSimulada())
    assert len(manifesto) == 2 + 78
    lidos = run_all.ler_manifesto(raiz_vazia / "data" / "MANIFEST.txt")
    assert [r["arquivo"] for r in lidos] == [r["arquivo"] for r in manifesto]
    for r in lidos:
        assert d.sha256_arquivo(raiz_vazia / r["arquivo"]) == r["sha256"]
    alert = [r for r in lidos if r["fonte"] == "infodengue_alertcity"]
    assert all(r["linhas"] == "3" and (r["ey_start"], r["ey_end"]) == ("2024", "2024") for r in alert)
    auditoria = (raiz_vazia / "data" / "AUDITORIA_DOWNLOAD.tsv").read_text(encoding="utf-8").splitlines()
    assert len([x for x in auditoria if not x.startswith("#")]) == 1 + 78
    assert (raiz_vazia / "data" / "DOWNLOAD_LOG.txt").is_file()
    assert not list((raiz_vazia / "data").glob(".download_tmp_*"))


def test_segunda_execucao_e_recusada(raiz_vazia):
    _executar(raiz_vazia, SessaoSimulada())
    antes = (raiz_vazia / "data" / "MANIFEST.txt").read_bytes()
    sessao = SessaoSimulada()
    with pytest.raises(d.FalhaDownload, match="já existe"):
        _executar(raiz_vazia, sessao)
    assert sessao.chamadas == [] and (raiz_vazia / "data" / "MANIFEST.txt").read_bytes() == antes


def test_falha_em_um_municipio_nao_congela_nada(raiz_vazia):
    sessao = SessaoSimulada(falhar=3_200_040)
    with pytest.raises(d.FalhaDownload, match="só com cabeçalho"):
        _executar(raiz_vazia, sessao)
    assert sum(1 for _, p in sessao.chamadas if p and p.get("geocode") == "3200040") == d.TENTATIVAS_PADRAO
    assert sorted(p.name for p in (raiz_vazia / "data").rglob("*")) == [".gitkeep", "raw"]


def test_precondicao_recusa_raw_nao_vazio(raiz_vazia):
    (raiz_vazia / "data" / "raw" / "sobra.csv").write_text("x")
    with pytest.raises(d.FalhaDownload, match="não está vazio"):
        d.verificar_precondicoes(raiz_vazia)


# ------------------------------------------------- 6. dados congelados

congelados = pytest.mark.skipif(not comum.MANIFESTO.is_file(), reason="dados ainda não congelados (item 2)")


@congelados
def test_dados_congelados_conferem_com_manifesto():
    assert run_all.conferir_dados() == 2 + d.N_MUNICIPIOS_ES


def _registros_alertcity() -> list[dict[str, str]]:
    return [r for r in run_all.ler_manifesto(comum.MANIFESTO) if r["fonte"] == "infodengue_alertcity"]


@congelados
def test_calendario_confere_com_data_iniSE_do_infodengue():
    cal = comum.calendario_se()
    divergentes = []
    for reg in _registros_alertcity():
        _, linhas = comum.ler_csv_alertcity((comum.RAIZ / reg["arquivo"]).read_bytes())
        divergentes += [(reg["geocode"], r["SE"], r["data_iniSE"]) for r in linhas
                        if cal.get(int(r["SE"]), date.min).isoformat() != r["data_iniSE"]]
    assert divergentes == []


@congelados
def test_auditoria_gravada_e_reproduzida_a_partir_dos_arquivos():
    linhas_tsv = [x for x in (comum.DIR_DATA / "AUDITORIA_DOWNLOAD.tsv").read_text(encoding="utf-8").splitlines()
                  if not x.startswith("#")]
    cab = linhas_tsv[0].split("\t")
    gravada = {r["geocode"]: r for r in (dict(zip(cab, x.split("\t"))) for x in linhas_tsv[1:])}
    cal = comum.calendario_se()
    regs = _registros_alertcity()
    assert len(regs) == len(gravada) == d.N_MUNICIPIOS_ES
    for reg in regs:
        _, linhas = comum.ler_csv_alertcity((comum.RAIZ / reg["arquivo"]).read_bytes())
        aud, _ = d.auditar_alertcity(linhas, cal, int(reg["geocode"]), reg["municipio"])
        assert {k: d._campo_tsv(v) for k, v in aud.items()} == gravada[reg["geocode"]]
        assert str(aud["linhas"]) == reg["linhas"]
# [/IA]
