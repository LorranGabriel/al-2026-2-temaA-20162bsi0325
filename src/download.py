# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – download, validação, auditoria e congelamento dos dados (item 2)
"""Download, validação, auditoria e congelamento dos dados brutos (Seção 5).

Executado **uma única vez**::

    python src/download.py            # ou: python -m src.download

Fontes (todas verificadas em 12/12/2026 antes da implementação):

1. IBGE, API de localidades — lista dos 78 municípios do ES:
   ``https://servicodados.ibge.gov.br/api/v1/localidades/estados/32/municipios``.
2. IBGE, API de agregados — Censo Demográfico 2022, tabela 4709, variável 93
   (população residente), nível N6 (município) restrito à UF 32 (decisão A5):
   ``https://servicodados.ibge.gov.br/api/v3/agregados/4709/periodos/2022/variaveis/93?localidades=N6[N3[32]]``.
3. InfoDengue, API ``alertcity`` — uma consulta por município cobrindo
   SE 1–53 de 2015 a 2025 (decisão A8), exatamente como no exemplo do
   enunciado: ``https://info.dengue.mat.br/api/alertcity?geocode=...&disease=dengue&format=csv&ew_start=1&ew_end=53&ey_start=2015&ey_end=2025``.

Saídas:

* ``data/raw/ibge/municipios_es.json``, ``data/raw/ibge/censo2022_populacao_es.json``
  e ``data/raw/infodengue/dengue_<geocode>_2015_2025.csv`` — bytes exatamente
  como recebidos (decisão A9);
* ``data/MANIFEST.txt`` — TSV lido por ``run_all.py`` (colunas em
  :data:`COLUNAS_MANIFESTO`): data/hora, URL efetivamente consultada,
  município, período, nº de linhas e SHA-256 de cada arquivo;
* ``data/AUDITORIA_DOWNLOAD.tsv`` — auditoria por município (semanas
  esperadas e ausentes, duplicatas, níveis, versões do modelo);
* ``data/DUPLICATAS_DOWNLOAD.tsv`` — cada SE repetida, com a classificação;
* ``data/DOWNLOAD_LOG.txt`` — cada tentativa de requisição e seu desfecho.

Garantias:

* recusa executar se ``data/MANIFEST.txt`` existe ou se ``data/raw/`` contém
  algo além de ``.gitkeep`` (o congelamento acontece uma vez e nada é
  sobrescrito);
* **tudo ou nada**: os arquivos são baixados em um diretório temporário e só
  vão para ``data/raw/`` depois que todas as respostas passaram na validação;
  o manifesto é escrito por último;
* nenhum dado é alterado, filtrado ou deduplicado aqui: a auditoria só
  detecta e documenta. O tratamento (lacunas, SE 53, duplicatas) é da Etapa 1.

Comportamentos observados das APIs em 12/12/2026, que motivam a validação:

* o ``alertcity`` responde HTTP 200 com um CSV só de cabeçalho quando o
  geocódigo não existe ou falta um parâmetro (a mensagem ``[EE]`` citada na
  documentação não aparece). Por isso o status HTTP não basta: resposta sem
  linhas é tratada como inválida (decisão A10);
* a consulta de 2015–2025 de uma vez chegou completa (574 SE para Serra, o
  máximo possível no período) e com níveis idênticos aos da consulta anual;
* ``notif_accum_year`` é a soma de ``casos`` no intervalo consultado, e não
  no ano (decisão A11);
* as linhas vêm em ordem decrescente de SE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence, TypeVar

import requests

if __package__ in (None, ""):  # execução como script: python src/download.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import comum  # noqa: E402

T = TypeVar("T")

URL_IBGE_MUNICIPIOS = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/32/municipios"
# O requests envia os colchetes codificados (N6%5BN3%5B32%5D%5D); verificado em 12/12/2026
# que o IBGE devolve resposta idêntica byte a byte à da forma literal. O manifesto
# registra a URL efetivamente enviada.
URL_IBGE_CENSO = ("https://servicodados.ibge.gov.br/api/v3/agregados/4709/periodos/2022/variaveis/93"
                  "?localidades=N6[N3[32]]")
URL_ALERTCITY = "https://info.dengue.mat.br/api/alertcity"

UF_ES = 32
N_MUNICIPIOS_ES = 78
CENSO_TABELA, CENSO_VARIAVEL, CENSO_PERIODO = "4709", "93", "2022"

USER_AGENT = f"download-academico/1.0 python-requests/{requests.__version__}"
TIMEOUT = (10.0, 60.0)          # (conexão, leitura), em segundos
PAUSA_PADRAO = 1.0              # segundos entre requisições consecutivas
TENTATIVAS_PADRAO = 4
ESPERAS = (2.0, 4.0, 8.0)       # espera antes da 2ª, 3ª e 4ª tentativas
RETRY_AFTER_MAX = 300.0         # teto para o cabeçalho Retry-After

ARQ_MUNICIPIOS = "data/raw/ibge/municipios_es.json"
ARQ_CENSO = "data/raw/ibge/censo2022_populacao_es.json"
MODELO_ARQ_ALERTCITY = "data/raw/infodengue/dengue_{geocode}_{ini}_{fim}.csv"

COLUNAS_MANIFESTO = ("arquivo", "sha256", "bytes", "linhas", "fonte", "geocode", "municipio",
                     "ey_start", "ey_end", "url", "obtido_em_utc", "http_status", "tentativas")
COLUNAS_AUDITORIA = ("geocode", "municipio_ibge", "municipio_infodengue", "nome_confere", "linhas",
                     "se_min", "se_max", "semanas_esperadas", "semanas_distintas", "semanas_ausentes",
                     "se_fora_calendario", "se_duplicadas", "duplicatas_identicas",
                     "duplicatas_divergentes", "data_iniSE_divergente", "nivel_1", "nivel_2",
                     "nivel_3", "nivel_4", "nivel_invalido", "versoes_modelo", "versao_min",
                     "versao_max")
COLUNAS_DUPLICATAS = ("geocode", "SE", "ocorrencias", "classificacao")

_ERROS_DE_REDE = (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)


class RespostaInvalida(Exception):
    """Resposta recebida que não passa na validação de conteúdo (gera nova tentativa)."""


class FalhaDownload(RuntimeError):
    """Falha definitiva: o download é abortado e nada é congelado."""


# ------------------------------------------------------------------ registro

def agora_utc() -> str:
    """Instante atual em UTC, ISO 8601 com segundos (ex.: 2026-12-12T10:00:00Z)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Registro:
    """Log das requisições: imprime cada evento e o guarda para ``DOWNLOAD_LOG.txt``."""

    def __init__(self, ecoar: bool = True) -> None:
        self.linhas: list[str] = []
        self.ecoar = ecoar

    def __call__(self, mensagem: str) -> None:
        linha = f"{agora_utc()}  {mensagem}"
        self.linhas.append(linha)
        if self.ecoar:
            print(linha, flush=True)


class Pausador:
    """Garante um intervalo mínimo entre o fim de uma requisição e o início da próxima.

    Args:
        pausa: intervalo mínimo, em segundos.
        dormir: função de espera (injetável nos testes).
        relogio: relógio monotônico (injetável nos testes).
    """

    def __init__(self, pausa: float, dormir: Callable[[float], None] = time.sleep,
                 relogio: Callable[[], float] = time.monotonic) -> None:
        self.pausa = pausa
        self.dormir = dormir
        self.relogio = relogio
        self._ultima: float | None = None

    def esperar(self) -> None:
        """Dorme o necessário para completar a pausa desde a última requisição."""
        if self._ultima is not None:
            falta = self.pausa - (self.relogio() - self._ultima)
            if falta > 0:
                self.dormir(falta)

    def marcar(self) -> None:
        """Registra o fim de uma requisição."""
        self._ultima = self.relogio()


# -------------------------------------------------------------- requisição

@dataclass(frozen=True)
class Obtido:
    """Resposta aceita, com os metadados que vão para o manifesto.

    Attributes:
        conteudo: bytes do corpo, exatamente como recebidos.
        url: URL efetivamente consultada (``Response.url``, após redirecionamentos).
        http_status: status HTTP da resposta aceita.
        obtido_em_utc: instante do início da requisição aceita.
        tentativas: nº de tentativas até a resposta aceita.
    """

    conteudo: bytes
    url: str
    http_status: int
    obtido_em_utc: str
    tentativas: int


def _retry_after(resposta: requests.Response) -> float:
    """Segundos pedidos pelo cabeçalho ``Retry-After`` (0 se ausente ou em formato de data)."""
    valor = resposta.headers.get("Retry-After", "").strip()
    try:
        return min(max(float(valor), 0.0), RETRY_AFTER_MAX)
    except ValueError:
        return 0.0


def obter(sessao: requests.Session, url: str, params: Mapping[str, str] | None,
          validar: Callable[[bytes], T], *, pausador: Pausador, registro: Registro,
          tentativas_max: int = TENTATIVAS_PADRAO, esperas: Sequence[float] = ESPERAS,
          dormir: Callable[[float], None] = time.sleep) -> tuple[Obtido, T]:
    """GET com validação de conteúdo e novas tentativas.

    Política:

    * falha de rede (conexão, tempo esgotado, corpo truncado), HTTP 429, HTTP
      5xx e conteúdo inválido (:class:`RespostaInvalida`) geram nova tentativa,
      após ``esperas[k]`` segundos (ou o ``Retry-After`` do servidor, se maior);
    * qualquer outro status (4xx, 3xx não seguido) aborta sem repetir;
    * entre duas requisições quaisquer há pelo menos ``pausador.pausa`` segundos.

    Args:
        validar: função que recebe os bytes e devolve o conteúdo interpretado
            ou levanta :class:`RespostaInvalida`.

    Returns:
        (resposta aceita, resultado de ``validar``).

    Raises:
        FalhaDownload: erro definitivo ou tentativas esgotadas.
    """
    motivo = "nenhuma tentativa"
    for tentativa in range(1, tentativas_max + 1):
        espera_servidor = 0.0
        pausador.esperar()
        inicio = agora_utc()
        try:
            resposta = sessao.get(url, params=params, timeout=TIMEOUT)
        except _ERROS_DE_REDE as exc:
            pausador.marcar()
            motivo = f"erro de rede {type(exc).__name__}: {exc}"
            alvo = url
        except requests.RequestException as exc:
            pausador.marcar()
            registro(f"GET {url} -> {type(exc).__name__}: {exc}: erro definitivo, sem nova tentativa")
            raise FalhaDownload(f"{type(exc).__name__} em {url}: {exc}") from exc
        else:
            pausador.marcar()
            alvo = resposta.url
            st = resposta.status_code
            if st == 200:
                try:
                    dados = validar(resposta.content)
                except RespostaInvalida as exc:
                    motivo = f"HTTP 200, conteúdo inválido: {exc}"
                else:
                    registro(f"GET {alvo} -> HTTP 200, {len(resposta.content)} B, aceito "
                             f"(tentativa {tentativa}/{tentativas_max})")
                    return Obtido(resposta.content, alvo, st, inicio, tentativa), dados
            elif st == 429 or 500 <= st <= 599:
                motivo = f"HTTP {st}"
                espera_servidor = _retry_after(resposta)
            else:
                registro(f"GET {alvo} -> HTTP {st}: erro definitivo, sem nova tentativa "
                         f"(tentativa {tentativa}/{tentativas_max})")
                raise FalhaDownload(f"HTTP {st} em {alvo}")
        if tentativa < tentativas_max:
            espera = max(esperas[min(tentativa - 1, len(esperas) - 1)], espera_servidor)
            registro(f"GET {alvo} -> {motivo} (tentativa {tentativa}/{tentativas_max}); "
                     f"nova tentativa em {espera:g} s")
            dormir(espera)
        else:
            registro(f"GET {alvo} -> {motivo} (tentativa {tentativa}/{tentativas_max}); tentativas esgotadas")
    raise FalhaDownload(f"{url}: {tentativas_max} tentativas sem resposta válida; último motivo: {motivo}")


# --------------------------------------------------------------- validação

def validar_municipios(conteudo: bytes) -> list[tuple[int, str]]:
    """Valida a lista de municípios do IBGE.

    Returns:
        Pares (código IBGE de 7 dígitos, nome), em ordem crescente de código.

    Raises:
        RespostaInvalida: JSON inválido, quantidade diferente de 78, código
        repetido, código fora do ES ou registro sem ``id``/``nome``.
    """
    try:
        dados = json.loads(conteudo.decode("utf-8"))
        pares = [(int(m["id"]), str(m["nome"])) for m in dados]
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
        raise RespostaInvalida(f"lista de municípios ilegível ({type(exc).__name__}: {exc})") from exc
    if len(pares) != N_MUNICIPIOS_ES:
        raise RespostaInvalida(f"{len(pares)} municípios; esperados {N_MUNICIPIOS_ES}")
    ids = [g for g, _ in pares]
    if len(set(ids)) != len(ids):
        raise RespostaInvalida("códigos IBGE repetidos")
    fora = [g for g in ids if not (3_200_000 <= g <= 3_299_999)]
    if fora:
        raise RespostaInvalida(f"códigos fora do ES (UF {UF_ES}): {fora}")
    if any(not nome.strip() for _, nome in pares):
        raise RespostaInvalida("município sem nome")
    return sorted(pares)


def validar_censo(conteudo: bytes, ids_esperados: Iterable[int]) -> dict[int, int]:
    """Valida a resposta do agregado 4709 (Censo 2022, população residente).

    Returns:
        ``{código IBGE: população residente em 2022}``.

    Raises:
        RespostaInvalida: estrutura inesperada, variável diferente da 93,
        municípios diferentes da lista do IBGE ou valor não inteiro.
    """
    try:
        dados = json.loads(conteudo.decode("utf-8"))
        (variavel,) = dados
        if str(variavel["id"]) != CENSO_VARIAVEL:
            raise RespostaInvalida(f"variável {variavel['id']}; esperada {CENSO_VARIAVEL}")
        (resultado,) = variavel["resultados"]
        pop = {int(s["localidade"]["id"]): s["serie"][CENSO_PERIODO] for s in resultado["series"]}
    except RespostaInvalida:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
        raise RespostaInvalida(f"agregado do Censo ilegível ({type(exc).__name__}: {exc})") from exc
    esperados = set(ids_esperados)
    if set(pop) != esperados:
        raise RespostaInvalida(f"municípios do Censo diferem da lista do IBGE "
                               f"(faltam {sorted(esperados - set(pop))}, sobram {sorted(set(pop) - esperados)})")
    nao_inteiros = {g: v for g, v in pop.items() if not str(v).isdigit()}
    if nao_inteiros:
        raise RespostaInvalida(f"população não inteira: {nao_inteiros}")
    return {g: int(v) for g, v in pop.items()}


def validar_alertcity(conteudo: bytes, ano_inicio: int, ano_fim: int) -> list[dict[str, str]]:
    """Valida o CSV de um município devolvido pelo ``alertcity``.

    Critérios: UTF-8; colunas exigidas presentes; ao menos uma linha de dados
    (CSV só com cabeçalho é a forma como a API sinaliza erro); toda SE no
    formato AAAASS com ano em [ano_inicio, ano_fim] e semana em 1..53; um único
    ``municipio_nome`` não vazio.

    Returns:
        Linhas do CSV (dicionários coluna → texto), na ordem recebida.

    Raises:
        RespostaInvalida: algum critério falhou.
    """
    try:
        _, linhas = comum.ler_csv_alertcity(conteudo)
    except comum.CSVInvalido as exc:
        raise RespostaInvalida(str(exc)) from exc
    if not linhas:
        raise RespostaInvalida("CSV só com cabeçalho (sem linhas de dados)")
    for linha in linhas:
        se = linha["SE"]
        if not (len(se) == 6 and se.isdigit() and ano_inicio <= int(se) // 100 <= ano_fim
                and 1 <= int(se) % 100 <= 53):
            raise RespostaInvalida(f"SE {se!r} fora do formato AAAASS ou do período {ano_inicio}–{ano_fim}")
    nomes = {linha["municipio_nome"] for linha in linhas}
    if len(nomes) != 1 or not next(iter(nomes)).strip():
        raise RespostaInvalida(f"municipio_nome inconsistente: {sorted(nomes)}")
    return linhas


# --------------------------------------------------------------- auditoria

def auditar_alertcity(linhas: Sequence[Mapping[str, str]], calendario: Mapping[int, date],
                      geocode: int, nome_ibge: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Audita as linhas recebidas de um município, sem alterá-las.

    Args:
        linhas: saída de :func:`validar_alertcity`.
        calendario: ``{SE: início}`` do período (:func:`src.comum.calendario_se`).

    Returns:
        (linha da auditoria com as colunas de :data:`COLUNAS_AUDITORIA`,
        lista de SE repetidas com as colunas de :data:`COLUNAS_DUPLICATAS`).
        Uma SE repetida é ``identica`` se todas as suas linhas são iguais
        campo a campo e ``divergente`` caso contrário.
    """
    por_se: dict[int, list[Mapping[str, str]]] = defaultdict(list)
    for linha in linhas:
        por_se[int(linha["SE"])].append(linha)
    observadas = set(por_se)
    duplicatas = []
    identicas = divergentes = 0
    for se in sorted(observadas):
        grupo = por_se[se]
        if len(grupo) > 1:
            iguais = all(g == grupo[0] for g in grupo[1:])
            if iguais:
                identicas += len(grupo) - 1
            else:
                divergentes += 1
            duplicatas.append({"geocode": geocode, "SE": se, "ocorrencias": len(grupo),
                               "classificacao": "identica" if iguais else "divergente"})
    niveis = Counter(linha["nivel"] for linha in linhas)
    validos = {str(k) for k in comum.NIVEIS}
    versoes = sorted({linha["versao_modelo"] for linha in linhas})
    nome_infodengue = linhas[0]["municipio_nome"]
    auditoria = {
        "geocode": geocode,
        "municipio_ibge": nome_ibge,
        "municipio_infodengue": nome_infodengue,
        "nome_confere": "sim" if comum.normalizar_nome(nome_infodengue) == comum.normalizar_nome(nome_ibge) else "nao",
        "linhas": len(linhas),
        "se_min": min(observadas),
        "se_max": max(observadas),
        "semanas_esperadas": len(calendario),
        "semanas_distintas": len(observadas),
        "semanas_ausentes": len(set(calendario) - observadas),
        "se_fora_calendario": len(observadas - set(calendario)),
        "se_duplicadas": len(duplicatas),
        "duplicatas_identicas": identicas,
        "duplicatas_divergentes": divergentes,
        "data_iniSE_divergente": sum(1 for linha in linhas if int(linha["SE"]) in calendario
                                     and linha["data_iniSE"] != calendario[int(linha["SE"])].isoformat()),
        **{f"nivel_{k}": niveis.get(str(k), 0) for k in comum.NIVEIS},
        "nivel_invalido": sum(n for v, n in niveis.items() if v not in validos),
        "versoes_modelo": len(versoes),
        "versao_min": versoes[0],
        "versao_max": versoes[-1],
    }
    return auditoria, duplicatas


# ------------------------------------------------------------ arquivos TSV

def _campo_tsv(valor: object) -> str:
    texto = "-" if valor is None or valor == "" else str(valor)
    if any(c in texto for c in "\t\r\n"):
        raise ValueError(f"campo com TAB ou quebra de linha não cabe em TSV: {texto!r}")
    return texto


def escrever_tsv(caminho: Path, colunas: Sequence[str], registros: Iterable[Mapping[str, object]],
                 comentarios: Iterable[str] = ()) -> None:
    """Grava um TSV com linhas de comentário (``# ...``), cabeçalho e registros.

    Campos vazios ou ``None`` são gravados como ``-``. Recusa campos com TAB
    ou quebra de linha (o leitor de ``run_all.py`` separa por TAB).
    """
    linhas = [f"# {c}" for c in comentarios]
    linhas.append("\t".join(colunas))
    for reg in registros:
        linhas.append("\t".join(_campo_tsv(reg[c]) for c in colunas))
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def sha256_bytes(conteudo: bytes) -> str:
    """SHA-256 hexadecimal de ``conteudo``."""
    return hashlib.sha256(conteudo).hexdigest()


def sha256_arquivo(caminho: Path) -> str:
    """SHA-256 hexadecimal do conteúdo binário de ``caminho``."""
    return sha256_bytes(caminho.read_bytes())


# ------------------------------------------------------------- execução

def verificar_precondicoes(raiz: Path) -> None:
    """Exige que os dados ainda não tenham sido congelados.

    Raises:
        FalhaDownload: ``data/MANIFEST.txt`` existe ou ``data/raw/`` contém
        algo além de ``.gitkeep``.
    """
    manifesto = raiz / "data" / "MANIFEST.txt"
    raw = raiz / "data" / "raw"
    if manifesto.exists():
        raise FalhaDownload(f"{manifesto.relative_to(raiz)} já existe: os dados já foram congelados. "
                            "O download é executado uma única vez e não sobrescreve nada.")
    existentes = sorted(p.relative_to(raiz).as_posix() for p in raw.rglob("*") if p.name != ".gitkeep")
    if existentes:
        raise FalhaDownload(f"data/raw/ não está vazio: {existentes[:5]}")


def executar(raiz: Path, sessao: requests.Session, *, pausa: float = PAUSA_PADRAO,
             tentativas_max: int = TENTATIVAS_PADRAO, dormir: Callable[[float], None] = time.sleep,
             registro: Registro | None = None, ano_inicio: int = comum.ANO_INICIO,
             ano_fim: int = comum.ANO_FIM) -> list[dict[str, object]]:
    """Baixa, valida, audita e congela os dados sob ``raiz`` (tudo ou nada).

    Args:
        raiz: raiz do repositório (os testes usam um diretório temporário).
        sessao: sessão HTTP (os testes injetam uma sessão simulada).

    Returns:
        Registros do manifesto, na ordem em que foram gravados.

    Raises:
        FalhaDownload: pré-condição violada, erro definitivo ou tentativas
        esgotadas. Nesse caso nada é gravado em ``data/``.
    """
    registro = registro if registro is not None else Registro()
    verificar_precondicoes(raiz)
    dir_data = raiz / "data"
    pausador = Pausador(pausa, dormir=dormir)
    opcoes = {"pausador": pausador, "registro": registro, "tentativas_max": tentativas_max, "dormir": dormir}
    inicio_utc = agora_utc()
    registro(f"início do download; período {ano_inicio}–{ano_fim}; pausa {pausa:g} s; "
             f"até {tentativas_max} tentativas por requisição")

    tmp = Path(tempfile.mkdtemp(prefix=".download_tmp_", dir=dir_data))
    try:
        manifesto: list[dict[str, object]] = []

        def guardar(arquivo: str, obtido: Obtido, linhas: int, fonte: str, geocode: object = None,
                    municipio: object = None, ey: tuple[object, object] = (None, None)) -> None:
            destino_tmp = tmp / arquivo
            destino_tmp.parent.mkdir(parents=True, exist_ok=True)
            destino_tmp.write_bytes(obtido.conteudo)
            manifesto.append({
                "arquivo": arquivo, "sha256": sha256_bytes(obtido.conteudo), "bytes": len(obtido.conteudo),
                "linhas": linhas, "fonte": fonte, "geocode": geocode, "municipio": municipio,
                "ey_start": ey[0], "ey_end": ey[1], "url": obtido.url,
                "obtido_em_utc": obtido.obtido_em_utc, "http_status": obtido.http_status,
                "tentativas": obtido.tentativas,
            })

        # 1. Municípios do ES (IBGE).
        obtido, municipios = obter(sessao, URL_IBGE_MUNICIPIOS, None, validar_municipios, **opcoes)
        guardar(ARQ_MUNICIPIOS, obtido, len(municipios), "ibge_localidades")
        ids = [g for g, _ in municipios]

        # 2. População do Censo 2022 (IBGE, agregado 4709, variável 93).
        obtido, populacao = obter(sessao, URL_IBGE_CENSO, None, lambda b: validar_censo(b, ids), **opcoes)
        guardar(ARQ_CENSO, obtido, len(populacao), f"ibge_censo2022_t{CENSO_TABELA}_v{CENSO_VARIAVEL}")

        # 3. Séries de alerta (InfoDengue alertcity), uma consulta por município.
        calendario = comum.calendario_se(ano_inicio, ano_fim)
        auditoria: list[dict[str, object]] = []
        duplicatas: list[dict[str, object]] = []
        for i, (geocode, nome) in enumerate(municipios, start=1):
            params = {"geocode": str(geocode), "disease": "dengue", "format": "csv", "ew_start": "1",
                      "ew_end": "53", "ey_start": str(ano_inicio), "ey_end": str(ano_fim)}
            obtido, linhas = obter(sessao, URL_ALERTCITY, params,
                                   lambda b: validar_alertcity(b, ano_inicio, ano_fim), **opcoes)
            arquivo = MODELO_ARQ_ALERTCITY.format(geocode=geocode, ini=ano_inicio, fim=ano_fim)
            guardar(arquivo, obtido, len(linhas), "infodengue_alertcity", geocode, nome, (ano_inicio, ano_fim))
            aud, dup = auditar_alertcity(linhas, calendario, geocode, nome)
            auditoria.append(aud)
            duplicatas.extend(dup)
            registro(f"[{i:2d}/{len(municipios)}] {geocode} {nome}: {len(linhas)} linhas, "
                     f"{aud['semanas_ausentes']} SE ausentes, {aud['se_duplicadas']} SE duplicadas, "
                     f"nome confere: {aud['nome_confere']}")

        # 4. Congelamento: confere de novo a pré-condição, move e confere os hashes em disco.
        verificar_precondicoes(raiz)
        for reg in manifesto:
            origem, destino = tmp / str(reg["arquivo"]), raiz / str(reg["arquivo"])
            destino.parent.mkdir(parents=True, exist_ok=True)
            os.replace(origem, destino)
            if sha256_arquivo(destino) != reg["sha256"]:
                raise FalhaDownload(f"hash em disco difere do recebido: {reg['arquivo']}")
        fim_utc = agora_utc()
        registro(f"fim do download: {len(manifesto)} arquivos congelados em data/raw/")

        # 5. Documentação do congelamento; o manifesto é escrito por último.
        cabecalho = [
            f"início (UTC): {inicio_utc}",
            f"fim (UTC): {fim_utc}",
            f"Python {platform.python_version()}; requests {requests.__version__}; {platform.platform()}",
            f"User-Agent: {USER_AGENT}",
            f"pausa entre requisições: {pausa:g} s; tentativas por requisição: até {tentativas_max}; "
            f"esperas entre tentativas: {', '.join(f'{e:g}' for e in ESPERAS)} s; "
            f"timeout (conexão, leitura): {TIMEOUT[0]:g} s, {TIMEOUT[1]:g} s",
        ]
        escrever_tsv(dir_data / "AUDITORIA_DOWNLOAD.tsv", COLUNAS_AUDITORIA, auditoria, [
            "Auditoria dos CSV do InfoDengue no momento do download (src/download.py). Nada foi alterado.",
            *cabecalho,
            f"calendário epidemiológico {ano_inicio}–{ano_fim}: {len(calendario)} SE (src/comum.py).",
            "semanas_ausentes: SE do calendário sem linha; se_fora_calendario: SE recebidas fora do calendário;",
            "se_duplicadas: SE com mais de uma linha; duplicatas_identicas: linhas excedentes iguais campo a campo;",
            "duplicatas_divergentes: SE repetidas com linhas diferentes; data_iniSE_divergente: data de início",
            "  diferente da prevista pelo calendário; nivel_invalido: nível vazio ou fora de 1..4;",
            "nome_confere: municipio_nome do InfoDengue igual ao nome do IBGE, sem acentos e caixa.",
        ])
        escrever_tsv(dir_data / "DUPLICATAS_DOWNLOAD.tsv", COLUNAS_DUPLICATAS, duplicatas, [
            "SE repetidas por município no momento do download (src/download.py). Nada foi removido;",
            "o critério de escolha entre linhas repetidas é aplicado e documentado na Etapa 1.",
            *cabecalho,
            f"total de SE repetidas: {len(duplicatas)}",
        ])
        (dir_data / "DOWNLOAD_LOG.txt").write_text(
            "\n".join(["# Log das requisições de src/download.py (uma linha por tentativa).", *registro.linhas]) + "\n",
            encoding="utf-8")
        escrever_tsv(dir_data / "MANIFEST.txt", COLUNAS_MANIFESTO, manifesto, [
            "MANIFEST dos dados brutos congelados - gerado por src/download.py (executado uma única vez).",
            "run_all.py confere o SHA-256 de cada arquivo e recusa arquivos de data/raw/ fora desta lista.",
            *cabecalho,
            "arquivo: caminho relativo à raiz do repositório; sha256: hash do conteúdo binário recebido;",
            "bytes: tamanho; linhas: registros de dados (linhas do CSV sem o cabeçalho; municípios nos JSON);",
            "url: URL efetivamente consultada; obtido_em_utc: início da requisição aceita;",
            "ey_start/ey_end: anos consultados (SE 1 a 53); '-': campo não se aplica.",
        ])
        return manifesto
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da linha de comando. Retorna 0 em sucesso e 1 em falha."""
    parser = argparse.ArgumentParser(description="Baixa e congela os dados brutos (executar uma única vez).")
    parser.add_argument("--pausa", type=float, default=PAUSA_PADRAO,
                        help=f"segundos entre requisições (padrão {PAUSA_PADRAO:g})")
    parser.add_argument("--tentativas", type=int, default=TENTATIVAS_PADRAO,
                        help=f"tentativas por requisição (padrão {TENTATIVAS_PADRAO})")
    args = parser.parse_args(argv)
    if args.pausa < PAUSA_PADRAO or args.tentativas < 1:
        parser.error(f"--pausa deve ser >= {PAUSA_PADRAO:g} e --tentativas >= 1")
    registro = Registro()
    with requests.Session() as sessao:
        sessao.headers["User-Agent"] = USER_AGENT
        try:
            manifesto = executar(comum.RAIZ, sessao, pausa=args.pausa, tentativas_max=args.tentativas,
                                 registro=registro)
        except FalhaDownload as exc:
            print(f"[download] FALHA: {exc}\n[download] Nada foi congelado em data/.", file=sys.stderr)
            return 1
    print(f"[download] {len(manifesto)} arquivos congelados; manifesto em data/MANIFEST.txt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
# [/IA]
