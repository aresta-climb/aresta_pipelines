# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do guardião de Fichas Técnicas co-locadas por dataset/modelo."""

from __future__ import annotations

from pathlib import Path

from tests.validador_fichas_tecnicas import (
    FICHAS_OBRIGATORIAS_GOLDEN_SET,
    validar_ficha_tecnica,
    validar_fichas_repositorio,
)


def test_validador_rejeita_ficha_ausente_sem_secoes_ou_com_ascii_art(tmp_path: Path):
    # 1. Ficha inexistente
    assert validar_ficha_tecnica(tmp_path / "nao_existe.md")

    # 2. Ficha incompleta e com ASCII art
    arq_ruim = tmp_path / "ruim.md"
    arq_ruim.write_text("# Titulo\n+---+---+\n| a | b |\n", encoding="utf-8")
    erros = validar_ficha_tecnica(arq_ruim)
    assert any("ASCII art" in e for e in erros)
    assert any("Objetivo" in e for e in erros)

    # 3. Ficha completa válida
    arq_bom = tmp_path / "bom.md"
    arq_bom.write_text(
        "# Ficha Técnica — dataset_teste\n\n"
        "## Objetivo\nTexto.\n\n"
        "## Fontes de Entrada\nTexto.\n\n"
        "## Regras de Limpeza e Método\nTexto.\n\n"
        "## Métricas Validadas Out-of-Fold\nTexto.\n\n"
        "## Limitações Conhecidas\nTexto.\n\n"
        "## Comando de Reprodução\n`uv run python scripts/construir_golden_set_v1.py`\n",
        encoding="utf-8",
    )
    assert validar_ficha_tecnica(arq_bom) == []


def test_todas_as_fichas_tecnicas_colocadas_do_golden_set_estao_conformes():
    raiz = Path(__file__).resolve().parents[1]
    assert len(FICHAS_OBRIGATORIAS_GOLDEN_SET) == 10
    erros = validar_fichas_repositorio(raiz)
    assert erros == [], "Fichas técnicas inválidas ou ausentes:\n" + "\n".join(erros)
