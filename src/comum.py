# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – utilidades comuns: caminhos, calendário epidemiológico, leitura do CSV (item 2)
"""Utilidades compartilhadas por ``download.py`` e pelas etapas E1–E8.

Este módulo **não acessa a rede** (pode ser importado por ``run_all.py``).

Conteúdo:

* caminhos do repositório e período do estudo;
* calendário epidemiológico (semanas epidemiológicas, SE, no formato AAAASS);
* leitura estrita do CSV da API ``alertcity`` do InfoDengue;
* normalização de nomes de municípios para comparação;
* carga das séries congeladas a partir do manifesto, com o critério de
  duplicatas (decisão A7) e o ordinal semanal (Etapa 1 em diante);
* população do Censo 2022 congelada (Etapa 8).

Calendário epidemiológico
-------------------------
A semana epidemiológica vai de domingo a sábado. A SE 1 de um ano é a
primeira semana (domingo–sábado) com pelo menos quatro dias no ano novo;
equivalentemente, a semana que contém a primeira quarta-feira de janeiro.
Logo, se 1º de janeiro cai de domingo a quarta-feira, a SE 1 começa no
domingo anterior ou igual a 1º de janeiro; se cai de quinta a sábado, começa
no domingo seguinte. Um ano epidemiológico tem 52 ou 53 semanas. A regra é
conferida contra as datas de início de semana (``data_iniSE``) enviadas pelo
InfoDengue nos testes (``tests/test_download.py``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATA = RAIZ / "data"
DIR_RAW = DIR_DATA / "raw"
MANIFESTO = DIR_DATA / "MANIFEST.txt"
DIR_CONFERENCIA = DIR_DATA / "conferencia"   # registros manuais dos Canais 2 e 3
DIR_RESULTS = RAIZ / "results"

SEMENTE = 2026  # toda aleatoriedade: numpy.random.default_rng(SEMENTE)

ANO_INICIO = 2015
ANO_FIM = 2025
NIVEIS = (1, 2, 3, 4)

GEOCODE_SERRA = 3205002
GEOCODE_ESCOLHIDO = 3205309  # Vitória

# Colunas do CSV do alertcity usadas pelo trabalho (as demais são preservadas
# no arquivo bruto, mas não são exigidas).
COLUNAS_ALERTCITY = ("data_iniSE", "SE", "nivel", "versao_modelo", "municipio_nome", "casos")


class CSVInvalido(ValueError):
    """Conteúdo que não é um CSV do alertcity bem formado."""


# ------------------------------------------------- calendário epidemiológico

def inicio_ano_epidemiologico(ano: int) -> date:
    """Domingo em que começa a SE 1 de ``ano``.

    ``date.weekday()`` numera segunda = 0 … domingo = 6; convertendo para
    domingo = 0 … sábado = 6, ``d`` é o dia da semana de 1º de janeiro.
    """
    jan1 = date(ano, 1, 1)
    d = (jan1.weekday() + 1) % 7
    if d <= 3:  # domingo a quarta: a semana de 1º/jan tem >= 4 dias no ano novo
        return jan1 - timedelta(days=d)
    return jan1 + timedelta(days=7 - d)


def semanas_no_ano(ano: int) -> int:
    """Número de semanas epidemiológicas de ``ano`` (52 ou 53)."""
    dias = (inicio_ano_epidemiologico(ano + 1) - inicio_ano_epidemiologico(ano)).days
    return dias // 7


def calendario_se(ano_inicio: int = ANO_INICIO, ano_fim: int = ANO_FIM) -> dict[int, date]:
    """Todas as SE de ``ano_inicio`` a ``ano_fim``, em ordem crescente.

    Returns:
        Dicionário ``{SE (AAAASS): data de início (domingo)}``; a ordem de
        inserção é cronológica e consecutivas distam exatamente 7 dias.
    """
    cal: dict[int, date] = {}
    for ano in range(ano_inicio, ano_fim + 1):
        inicio = inicio_ano_epidemiologico(ano)
        for semana in range(1, semanas_no_ano(ano) + 1):
            cal[ano * 100 + semana] = inicio + timedelta(weeks=semana - 1)
    return cal


# ------------------------------------------------------------ leitura do CSV

def ler_csv_alertcity(conteudo: bytes) -> tuple[list[str], list[dict[str, str]]]:
    """Decodifica (UTF-8 estrito) e lê um CSV do alertcity.

    Returns:
        (cabeçalho, linhas como dicionários coluna → texto).

    Raises:
        CSVInvalido: bytes que não são UTF-8, conteúdo vazio, linha com número
        de campos diferente do cabeçalho ou colunas de :data:`COLUNAS_ALERTCITY`
        ausentes.
    """
    try:
        texto = conteudo.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CSVInvalido(f"conteúdo não é UTF-8 ({exc})") from exc
    leitor = csv.reader(io.StringIO(texto, newline=""))
    try:
        cabecalho = next(leitor)
    except StopIteration:
        raise CSVInvalido("conteúdo vazio (sem cabeçalho)") from None
    ausentes = [c for c in COLUNAS_ALERTCITY if c not in cabecalho]
    if ausentes:
        raise CSVInvalido(f"colunas ausentes no cabeçalho: {ausentes}")
    if len(set(cabecalho)) != len(cabecalho):
        raise CSVInvalido("cabeçalho com colunas repetidas")
    linhas = []
    for num, campos in enumerate(leitor, start=2):
        if not campos:
            continue
        if len(campos) != len(cabecalho):
            raise CSVInvalido(f"linha {num} com {len(campos)} campos; cabeçalho tem {len(cabecalho)}")
        linhas.append(dict(zip(cabecalho, campos)))
    return cabecalho, linhas


def normalizar_nome(nome: str) -> str:
    """Nome sem acentos, em minúsculas e com espaços simples (para comparar fontes)."""
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", nome) if not unicodedata.combining(c))
    return " ".join(sem_acento.casefold().split())


# ------------------------------------------------ manifesto e dados congelados

def ler_tsv(caminho: Path) -> list[dict[str, str]]:
    """Lê um TSV com linhas de comentário ``# ...`` e cabeçalho (manifesto, auditorias)."""
    linhas = [x for x in caminho.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    cabecalho = linhas[0].split("\t")
    return [dict(zip(cabecalho, x.split("\t"))) for x in linhas[1:]]


def registros_manifesto(fonte: str, manifesto: Path = MANIFESTO) -> list[dict[str, str]]:
    """Registros do manifesto de uma fonte (ex.: ``infodengue_alertcity``), em ordem de geocódigo.

    As etapas leem os dados **somente** pelos caminhos do manifesto.
    """
    regs = [r for r in ler_tsv(manifesto) if r["fonte"] == fonte]
    if not regs:
        raise FileNotFoundError(f"nenhum registro da fonte {fonte!r} em {manifesto}")
    return sorted(regs, key=lambda r: r["geocode"])


def ler_bytes_conferidos(registro: Mapping[str, str], raiz: Path = RAIZ) -> bytes:
    """Bytes de um arquivo do manifesto, conferindo o SHA-256.

    Raises:
        ValueError: se o hash do arquivo difere do manifesto.
    """
    conteudo = (raiz / registro["arquivo"]).read_bytes()
    obtido = hashlib.sha256(conteudo).hexdigest()
    if obtido != registro["sha256"]:
        raise ValueError(f"SHA-256 de {registro['arquivo']} difere do manifesto")
    return conteudo


def populacao_censo2022(manifesto: Path = MANIFESTO, raiz: Path = RAIZ) -> dict[int, int]:
    """População residente do Censo 2022 por município (agregado 4709, variável 93)."""
    (reg,) = [r for r in ler_tsv(manifesto) if r["fonte"].startswith("ibge_censo2022")]
    dados = json.loads(ler_bytes_conferidos(reg, raiz).decode("utf-8"))
    return {int(s["localidade"]["id"]): int(s["serie"]["2022"]) for s in dados[0]["resultados"][0]["series"]}


# ------------------------------------------------ duplicatas e série semanal

class DuplicataIndecidivel(ValueError):
    """SE repetida cujas linhas divergem e empatam na versão do modelo mais recente."""


_VERSAO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def deduplicar(linhas: Sequence[Mapping[str, str]]) -> tuple[list[Mapping[str, str]], list[dict[str, str]]]:
    """Aplica o critério de duplicatas (decisão A7) a um município.

    Critério, por SE com mais de uma linha:

    1. linhas idênticas campo a campo: mantém-se uma (nenhuma informação se perde);
    2. linhas divergentes: mantém-se a de ``versao_modelo`` mais recente, porque o
       InfoDengue recalcula semanas passadas e a versão mais recente é a que o
       sistema publica; as demais são descartadas e registradas;
    3. divergentes empatadas na versão mais recente: erro
       (:class:`DuplicataIndecidivel`), a investigar manualmente.

    Returns:
        (linhas mantidas, na ordem original de primeira ocorrência;
        registro das linhas descartadas com SE, versão e critério).

    Raises:
        ValueError: ``versao_modelo`` fora do formato AAAA-MM-DD (a comparação
            de versões depende desse formato).
        DuplicataIndecidivel: caso 3.
    """
    por_se: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for linha in linhas:
        if not _VERSAO.match(linha["versao_modelo"]):
            raise ValueError(f"versao_modelo fora do formato AAAA-MM-DD: {linha['versao_modelo']!r}")
        por_se[linha["SE"]].append(linha)
    mantidas, descartadas = [], []
    for se, grupo in por_se.items():
        distintas: list[Mapping[str, str]] = []
        for g in grupo:
            if g not in distintas:
                distintas.append(g)
        if len(distintas) == 1:
            mantidas.append(grupo[0])
            descartadas += [{"SE": se, "versao_modelo": g["versao_modelo"], "criterio": "identica"}
                            for g in grupo[1:]]
            continue
        recente = max(g["versao_modelo"] for g in distintas)
        candidatas = [g for g in distintas if g["versao_modelo"] == recente]
        if len(candidatas) != 1:
            raise DuplicataIndecidivel(f"SE {se}: {len(candidatas)} linhas diferentes com versao_modelo {recente}")
        mantidas.append(candidatas[0])
        descartadas += [{"SE": se, "versao_modelo": g["versao_modelo"], "criterio": "versao_mais_antiga"
                         if g["versao_modelo"] != recente else "identica"}
                        for g in grupo if g is not candidatas[0]]
    return mantidas, descartadas


def ordinal_por_se(ano_inicio: int = ANO_INICIO, ano_fim: int = ANO_FIM) -> dict[int, int]:
    """Ordinal semanal (decisão A7): posição da SE no calendário, 0, 1, 2, …

    Duas semanas são consecutivas sse seus ordinais diferem de 1, inclusive na
    virada de um ano com SE 53 (202053 → 202101).
    """
    return {se: k for k, se in enumerate(calendario_se(ano_inicio, ano_fim))}


def nivel_inteiro(texto: str) -> int:
    """Nível 1..4; qualquer outro valor (vazio, fora da escala) vira 0 = "sem nível"."""
    return int(texto) if texto in {str(k) for k in NIVEIS} else 0


@dataclass(frozen=True)
class Serie:
    """Série semanal de um município, deduplicada e em ordem crescente de SE.

    Attributes:
        geocode, municipio: código IBGE e nome (do IBGE, via manifesto).
        dados: DataFrame com ``SE``, ``ordinal``, ``data_iniSE``, ``nivel``
            (0 = sem nível), ``versao_modelo``, ``casos``, ``casprov``
            (NaN se vazio), ``receptivo``, ``transmissao``, ``nivel_inc``.
        linhas_recebidas: linhas no arquivo bruto, antes da deduplicação.
        descartadas: linhas descartadas pelo critério de duplicatas.
    """

    geocode: int
    municipio: str
    dados: pd.DataFrame
    linhas_recebidas: int
    descartadas: tuple[dict[str, str], ...]


def montar_serie(linhas: Sequence[Mapping[str, str]], geocode: int, municipio: str,
                 ordinal: Mapping[int, int] | None = None) -> Serie:
    """Deduplica, ordena e tipa as linhas de um município.

    Raises:
        ValueError: SE fora do calendário do período.
    """
    ordinal = ordinal if ordinal is not None else ordinal_por_se()
    mantidas, descartadas = deduplicar(linhas)
    fora = sorted({int(x["SE"]) for x in mantidas} - set(ordinal))
    if fora:
        raise ValueError(f"{geocode}: SE fora do calendário: {fora[:5]}")
    df = pd.DataFrame({
        "SE": [int(x["SE"]) for x in mantidas],
        "data_iniSE": [x["data_iniSE"] for x in mantidas],
        "nivel": [nivel_inteiro(x["nivel"]) for x in mantidas],
        "versao_modelo": [x["versao_modelo"] for x in mantidas],
        "casos": pd.to_numeric([x["casos"] for x in mantidas], errors="coerce"),
        "casprov": pd.to_numeric([x.get("casprov", "") for x in mantidas], errors="coerce"),
        "receptivo": [x.get("receptivo", "") for x in mantidas],
        "transmissao": [x.get("transmissao", "") for x in mantidas],
        "nivel_inc": [x.get("nivel_inc", "") for x in mantidas],
    })
    df.insert(1, "ordinal", df["SE"].map(ordinal).astype(np.int64))
    df = df.sort_values("SE", kind="mergesort").reset_index(drop=True)
    return Serie(geocode, municipio, df, len(linhas), tuple(descartadas))


COLUNAS_VERIFICACAO = ("verificacao", "escopo", "caminho_1", "caminho_2", "valor_1", "valor_2",
                       "discrepancia", "tolerancia", "aprovado")


def linha_verificacao(verificacao: str, escopo: object, caminho_1: str, caminho_2: str, valor_1: object,
                      valor_2: object, tolerancia: float = 0.0, discrepancia: float | None = None) -> dict[str, object]:
    """Uma linha de ``results/tabelas/verificacao_<etapa>.csv`` (colunas :data:`COLUNAS_VERIFICACAO`).

    Discrepância: a informada; senão ``|valor_1 − valor_2|`` para números e
    0/1 (igual/diferente) para textos. Aprovado se discrepância <= tolerância.
    Para verificações de desigualdade (ex.: P >= 0), quem chama informa a
    violação como discrepância.
    """
    if discrepancia is None:
        numeros = (int, float, np.integer, np.floating)
        if isinstance(valor_1, numeros) and isinstance(valor_2, numeros):
            discrepancia = abs(float(valor_1) - float(valor_2))
        else:
            discrepancia = 0.0 if valor_1 == valor_2 else 1.0
    return {"verificacao": verificacao, "escopo": escopo, "caminho_1": caminho_1, "caminho_2": caminho_2,
            "valor_1": valor_1, "valor_2": valor_2, "discrepancia": float(discrepancia), "tolerancia": tolerancia,
            "aprovado": "sim" if discrepancia <= tolerancia else "nao"}


def carregar_series(manifesto: Path = MANIFESTO, raiz: Path = RAIZ) -> dict[int, Serie]:
    """Todas as séries do InfoDengue congeladas, conferindo o SHA-256 de cada arquivo."""
    ordinal = ordinal_por_se()
    series = {}
    for reg in registros_manifesto("infodengue_alertcity", manifesto):
        _, linhas = ler_csv_alertcity(ler_bytes_conferidos(reg, raiz))
        geo = int(reg["geocode"])
        series[geo] = montar_serie(linhas, geo, reg["municipio"], ordinal)
    return series
# [/IA]
