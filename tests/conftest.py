# [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – configuração do pytest: compila libmarkov
"""Configuração do pytest.

Antes de coletar os testes, executa ``make lib``. O make só recompila se
``markov.c``/``markov.h`` forem mais novos que a biblioteca. Assim, um clone
limpo funciona com ``pip install -r requirements.txt`` seguido de ``pytest``,
e os testes nunca rodam contra uma biblioteca desatualizada.
"""

import pytest

from src import cbind


def pytest_configure(config: pytest.Config) -> None:
    """Garante ``build/libmarkov`` atualizada; aborta a sessão se não compilar."""
    try:
        cbind.compilar_biblioteca(somente_se_ausente=False)
    except RuntimeError as exc:
        raise pytest.UsageError(str(exc)) from exc
# [/IA]
