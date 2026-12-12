# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – utilidades gráficas comuns às etapas (estilo, vírgula decimal, gravação reprodutível)
"""Utilidades gráficas compartilhadas pelas etapas.

* :data:`ESTILO` — parâmetros do matplotlib para figuras de relatório
  (fonte 7–8 pt, eixos finos, sem bordas superior e direita);
* :func:`virgula` e :func:`formatador_virgula` — números com vírgula
  decimal, como no texto do relatório (ABNT);
* :func:`salvar_figura` — grava PDF e PNG (300 dpi) sem data de criação,
  de modo que duas execuções produzam arquivos idênticos byte a byte.

Todas as figuras são legíveis em preto e branco: escala de cinza
(``Greys``), linhas pretas e marcadores; nenhuma informação depende de cor.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem janela: run_all roda sem display

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ESTILO = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
}


def virgula(texto: str) -> str:
    """Troca o ponto decimal por vírgula em um texto já formatado."""
    return texto.replace(".", ",")


def formatador_virgula(casas: int) -> FuncFormatter:
    """Formatador de eixo com ``casas`` decimais e vírgula."""
    return FuncFormatter(lambda v, _pos: virgula(f"{v:.{casas}f}"))


def milhar(n: int) -> str:
    """Inteiro com ponto de milhar (44.694)."""
    return f"{n:,}".replace(",", ".")


def salvar_figura(fig: plt.Figure, base: Path) -> list[Path]:
    """Grava ``base.pdf`` e ``base.png`` (300 dpi) sem data de criação (arquivos reprodutíveis)."""
    base.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = base.with_suffix(".pdf"), base.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return [pdf, png]
# [/IA]
