# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – utilidades comuns: caminhos, calendário epidemiológico, leitura do CSV (item 2)
"""Utilidades compartilhadas por ``download.py`` e pelas etapas E1–E8.

Este módulo **não acessa a rede** (pode ser importado por ``run_all.py``).

Conteúdo:

* caminhos do repositório e período do estudo;
* calendário epidemiológico (semanas epidemiológicas, SE, no formato AAAASS);
* leitura estrita do CSV da API ``alertcity`` do InfoDengue;
* normalização de nomes de municípios para comparação.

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
import io
import unicodedata
from datetime import date, timedelta
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATA = RAIZ / "data"
DIR_RAW = DIR_DATA / "raw"
MANIFESTO = DIR_DATA / "MANIFEST.txt"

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
# [/IA]
