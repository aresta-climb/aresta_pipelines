# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do guardião de Fichas Técnicas e guia arquitetural co-locados."""

from __future__ import annotations

from pathlib import Path

from tests.validador_fichas_tecnicas import (
    DOCUMENTOS_ARQUITETURA_ONNX,
    FICHAS_OBRIGATORIAS_CONSENSO,
    FICHAS_OBRIGATORIAS_GOLDEN_SET,
    validar_ficha_tecnica,
    validar_fichas_repositorio,
)


def test_validador_rejeita_ficha_ausente_sem_secoes_ou_com_ascii_art(tmp_path: Path):
    assert validar_ficha_tecnica(tmp_path / "nao_existe.md")

    arq_ruim = tmp_path / "ruim.md"
    arq_ruim.write_text("# Titulo\n+---+---+\n| a | b |\n", encoding="utf-8")
    erros = validar_ficha_tecnica(arq_ruim)
    assert any("ASCII art" in e for e in erros)
    assert any("Objetivo" in e for e in erros)

    arq_bom = tmp_path / "bom.md"
    arq_bom.write_text(
        "# Ficha Técnica — dataset_teste\n\n"
        "## Objetivo\nTexto.\n\n"
        "## Fontes de Entrada\nTexto.\n\n"
        "## Regras de Limpeza e Método\nTexto.\n\n"
        "## Métricas Validadas Out-of-Fold\nTexto.\n\n"
        "## Limitações Conhecidas\nTexto.\n\n"
        "## Comando de Reprodução\n`uv run --no-sync python scripts/construir_golden_set_v2.py`\n",
        encoding="utf-8",
    )
    assert validar_ficha_tecnica(arq_bom) == []


def test_todas_as_fichas_tecnicas_e_arquitetura_onnx_estao_conformes():
    raiz = Path(__file__).resolve().parents[1]
    assert len(FICHAS_OBRIGATORIAS_GOLDEN_SET) == 9
    assert len(FICHAS_OBRIGATORIAS_CONSENSO) == 3
    assert len(DOCUMENTOS_ARQUITETURA_ONNX) == 1
    erros = validar_fichas_repositorio(raiz)
    assert erros == [], "Fichas técnicas ou docs arquiteturais inválidos:\n" + "\n".join(erros)
