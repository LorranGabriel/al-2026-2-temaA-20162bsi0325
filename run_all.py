# [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – orquestrador run_all.py
"""Regenera todas as tabelas (CSV) e figuras a partir dos dados congelados.

Uso::

    python run_all.py

Passos, nesta ordem:

1. confere a versão do Python (>= 3.10);
2. bloqueia o acesso à rede no processo Python (guarda em ``socket``), de modo
   que qualquer tentativa de conexão TCP/UDP ou de resolução de nomes falhe
   com :class:`RedeBloqueada`;
3. confere o SHA-256 de cada arquivo listado em ``data/MANIFEST.txt`` e exige
   que todo arquivo de ``data/raw/`` esteja no manifesto;
4. compila a biblioteca C com ``make lib`` se ela não existir;
5. executa ``main()`` de cada módulo listado em :data:`ETAPAS`, na ordem;
6. registra o tempo de cada etapa e o total em
   ``results/logs/run_all_tempo.txt``.

Formato de ``data/MANIFEST.txt`` (produzido por ``src/download.py``):

* linhas iniciadas por ``#`` são metadados/comentários;
* a primeira linha restante é um cabeçalho separado por TAB que contém, no
  mínimo, as colunas ``sha256`` e ``arquivo`` (caminho relativo à raiz do
  repositório); as demais colunas (data/hora, URL, nº de linhas) são lidas
  por nome e ignoradas aqui;
* cada linha seguinte descreve um arquivo, com os campos separados por TAB.

Códigos de saída: 0 sucesso; 2 manifesto ausente ou malformado; 3 hash
divergente ou arquivo não registrado; 4 falha na compilação; 5 versão do
Python insuficiente.
"""

from __future__ import annotations

import hashlib
import importlib
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
MANIFESTO = RAIZ / "data" / "MANIFEST.txt"
DIR_RAW = RAIZ / "data" / "raw"
DIR_LOGS = RAIZ / "results" / "logs"

# Módulos executados por run_all, na ordem (ex.: "src.etapa1").
# A lista cresce à medida que cada etapa é implementada.
ETAPAS: list[str] = []


class RedeBloqueada(RuntimeError):
    """Erro levantado quando o código tenta acessar a rede durante run_all."""


def caminho_biblioteca() -> Path:
    """Caminho esperado da biblioteca compartilhada gerada pelo Makefile."""
    if sys.platform.startswith("win"):
        ext = "dll"
    elif sys.platform == "darwin":
        ext = "dylib"
    else:
        ext = "so"
    return RAIZ / "build" / f"libmarkov.{ext}"


def conferir_python() -> None:
    """Interrompe a execução se o Python for anterior ao 3.10."""
    if sys.version_info < (3, 10):
        print(f"[run_all] Python >= 3.10 é obrigatório; encontrado {platform.python_version()}.", file=sys.stderr)
        sys.exit(5)


def bloquear_rede() -> None:
    """Substitui as funções de conexão de ``socket`` por versões que recusam.

    Bloqueia ``connect``/``connect_ex`` de sockets IPv4/IPv6 e a resolução de
    nomes (``getaddrinfo``, ``create_connection``). Sockets locais (AF_UNIX)
    continuam permitidos. A guarda vale para este processo; os subprocessos
    iniciados aqui (apenas ``make``) não acessam a rede.
    """
    familias_rede = {socket.AF_INET, socket.AF_INET6}
    connect_original = socket.socket.connect
    connect_ex_original = socket.socket.connect_ex

    def _mensagem(alvo: object) -> str:
        return f"run_all.py não acessa a internet: conexão para {alvo!r} bloqueada."

    def connect_guardado(self: socket.socket, endereco: object) -> None:
        if self.family in familias_rede:
            raise RedeBloqueada(_mensagem(endereco))
        return connect_original(self, endereco)

    def connect_ex_guardado(self: socket.socket, endereco: object) -> int:
        if self.family in familias_rede:
            raise RedeBloqueada(_mensagem(endereco))
        return connect_ex_original(self, endereco)

    def recusar(*args: object, **kwargs: object) -> None:
        raise RedeBloqueada(_mensagem(args[0] if args else kwargs))

    socket.socket.connect = connect_guardado  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex_guardado  # type: ignore[method-assign]
    socket.getaddrinfo = recusar  # type: ignore[assignment]
    socket.create_connection = recusar  # type: ignore[assignment]


def sha256_arquivo(caminho: Path) -> str:
    """SHA-256 (hexadecimal) do conteúdo binário de ``caminho``."""
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def ler_manifesto(caminho: Path) -> list[dict[str, str]]:
    """Lê o manifesto TSV e devolve uma lista de registros (dicionários).

    Raises:
        SystemExit: com código 2 se o arquivo não existe ou está malformado.
    """
    if not caminho.is_file():
        print(
            f"[run_all] {caminho.relative_to(RAIZ)} não encontrado.\n"
            "          Os dados ainda não foram baixados e congelados: execute\n"
            "          'python src/download.py' UMA única vez (item 2) e versione data/.",
            file=sys.stderr,
        )
        sys.exit(2)
    linhas = [
        linha.rstrip("\n")
        for linha in caminho.read_text(encoding="utf-8").splitlines()
        if linha.strip() and not linha.startswith("#")
    ]
    if not linhas:
        print("[run_all] MANIFEST.txt sem cabeçalho nem registros.", file=sys.stderr)
        sys.exit(2)
    cabecalho = linhas[0].split("\t")
    if "sha256" not in cabecalho or "arquivo" not in cabecalho:
        print("[run_all] Cabeçalho do MANIFEST.txt sem as colunas 'sha256' e 'arquivo'.", file=sys.stderr)
        sys.exit(2)
    registros = []
    for num, linha in enumerate(linhas[1:], start=2):
        campos = linha.split("\t")
        if len(campos) != len(cabecalho):
            print(f"[run_all] MANIFEST.txt: registro {num} com {len(campos)} campos; esperado {len(cabecalho)}.",
                  file=sys.stderr)
            sys.exit(2)
        registros.append(dict(zip(cabecalho, campos)))
    return registros


def conferir_dados() -> int:
    """Confere hashes do manifesto e a cobertura de ``data/raw/``.

    Returns:
        Número de arquivos conferidos.

    Raises:
        SystemExit: código 3 se algum hash diverge, se um arquivo listado não
        existe ou se há arquivo em ``data/raw/`` fora do manifesto.
    """
    registros = ler_manifesto(MANIFESTO)
    erros: list[str] = []
    listados: set[Path] = set()
    for reg in registros:
        caminho = (RAIZ / reg["arquivo"]).resolve()
        listados.add(caminho)
        if not caminho.is_file():
            erros.append(f"ausente: {reg['arquivo']}")
            continue
        obtido = sha256_arquivo(caminho)
        if obtido != reg["sha256"].strip().lower():
            erros.append(f"hash divergente: {reg['arquivo']} (manifesto {reg['sha256']}, obtido {obtido})")
    for caminho in sorted(DIR_RAW.rglob("*")):
        if caminho.is_file() and caminho.name != ".gitkeep" and caminho.resolve() not in listados:
            erros.append(f"não registrado no manifesto: {caminho.relative_to(RAIZ)}")
    if erros:
        print("[run_all] Dados NÃO conferem com o manifesto:", file=sys.stderr)
        for e in erros:
            print(f"          - {e}", file=sys.stderr)
        sys.exit(3)
    return len(registros)


def garantir_biblioteca() -> Path:
    """Compila ``libmarkov`` com ``make lib`` se a biblioteca não existir.

    Raises:
        SystemExit: código 4 se ``make`` não existe ou a compilação falha.
    """
    lib = caminho_biblioteca()
    if lib.is_file():
        return lib
    print(f"[run_all] {lib.relative_to(RAIZ)} ausente; executando 'make lib'.")
    try:
        subprocess.run(["make", "lib"], cwd=RAIZ, check=True)
    except FileNotFoundError:
        print("[run_all] 'make' não encontrado. Instale gcc e make (Ubuntu: sudo apt install build-essential).",
              file=sys.stderr)
        sys.exit(4)
    except subprocess.CalledProcessError as exc:
        print(f"[run_all] 'make lib' falhou (código {exc.returncode}).", file=sys.stderr)
        sys.exit(4)
    if not lib.is_file():
        print(f"[run_all] 'make lib' terminou, mas {lib.relative_to(RAIZ)} não foi gerada.", file=sys.stderr)
        sys.exit(4)
    return lib


def executar_etapas() -> list[tuple[str, float]]:
    """Importa cada módulo de :data:`ETAPAS` e chama seu ``main()``.

    Returns:
        Lista de pares (módulo, segundos gastos).
    """
    tempos = []
    for nome in ETAPAS:
        print(f"[run_all] {nome} ...", flush=True)
        t0 = time.perf_counter()
        importlib.import_module(nome).main()
        dt = time.perf_counter() - t0
        tempos.append((nome, dt))
        print(f"[run_all] {nome} concluída em {dt:.1f} s", flush=True)
    return tempos


def registrar_tempo(tempos: list[tuple[str, float]], total: float, n_arquivos: int) -> Path:
    """Grava o tempo de execução e o ambiente em ``results/logs/run_all_tempo.txt``."""
    DIR_LOGS.mkdir(parents=True, exist_ok=True)
    destino = DIR_LOGS / "run_all_tempo.txt"
    linhas = [
        f"# run_all.py - {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"# Python {platform.python_version()} - {platform.platform()}",
        f"# arquivos de dados conferidos: {n_arquivos}",
        "etapa\tsegundos",
        *[f"{nome}\t{dt:.2f}" for nome, dt in tempos],
        f"TOTAL\t{total:.2f}",
    ]
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return destino


def main() -> None:
    """Ponto de entrada: executa os passos 1 a 6 descritos no módulo."""
    t0 = time.perf_counter()
    conferir_python()
    bloquear_rede()
    n_arquivos = conferir_dados()
    print(f"[run_all] {n_arquivos} arquivos conferem com data/MANIFEST.txt.")
    garantir_biblioteca()
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    tempos = executar_etapas()
    total = time.perf_counter() - t0
    destino = registrar_tempo(tempos, total, n_arquivos)
    print(f"[run_all] Concluído em {total:.1f} s; tempo registrado em {destino.relative_to(RAIZ)}.")


if __name__ == "__main__":
    main()
# [/IA]
