# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Validador automatizado das Fichas Técnicas em Markdown co-locadas por dataset e modelo."""

from __future__ import annotations

import re
from pathlib import Path

FICHAS_OBRIGATORIAS_GOLDEN_SET: tuple[str, ...] = (
    "inmet_limpo_v1",
    "cemaden_limpo_v1",
    "combinado_pontual_v1",
    "inpe_merge_calibrado_v1",
    "pardig_nrt_calibrado_v1",
    "combinado_areal_0p10_v1",
    "combinado_hibrido_v1",
    "raios_glm_horario_v1",
    "xgboost_hurdle_causal_v1",
    "mlp_residual_onnx_v1",
)

FICHAS_OBRIGATORIAS_RAIOS: tuple[str, ...] = (
    "mlp_raios_multihead_7d_v1",
)

SECOES_MINIMAS_OBRIGATORIAS: tuple[tuple[str, str], ...] = (
    ("Objetivo", r"(?im)^##\s+Objetivo\b"),
    ("Fontes de Entrada", r"(?im)^##\s+Fontes de Entrada\b"),
    ("Regras de Limpeza/Método", r"(?im)^##\s+(?:Regras de Limpeza|Método\b)"),
    ("Métricas Validadas Out-of-Fold", r"(?im)^##\s+Métricas Validadas Out-of-Fold\b"),
    ("Limitações Conhecidas", r"(?im)^##\s+Limitações Conhecidas\b"),
    ("Comando de Reprodução", r"(?im)^##\s+Comando de Reprodução\b"),
)

_PADRAO_ASCII_ART = re.compile(r"(\+[-=]{2,}\+|[┌┐└┘├┤┬┴┼│─]{2,})")


def validar_ficha_tecnica(caminho: Path) -> list[str]:
    """Valida a existência, ausência de ASCII art e seções obrigatórias de uma ficha técnica."""
    if not caminho.exists():
        return [f"Ficha técnica ausente: {caminho}"]
    texto = caminho.read_text(encoding="utf-8")
    erros: list[str] = []
    if _PADRAO_ASCII_ART.search(texto):
        erros.append(f"{caminho.name}: contém tabela/diagrama em ASCII art proibido.")
    for nome, padrao in SECOES_MINIMAS_OBRIGATORIAS:
        if not re.search(padrao, texto):
            erros.append(f"{caminho.name}: seção obrigatória ausente ({nome}).")
    return erros


def validar_fichas_repositorio(raiz_repo: Path) -> list[str]:
    """Audita todas as Fichas Técnicas co-locadas em `observacoes/` e `raios/`."""
    pasta_obs = raiz_repo / "src" / "aresta_pipelines" / "observacoes"
    pasta_raios = raiz_repo / "src" / "aresta_pipelines" / "raios"
    erros: list[str] = []
    for identificador in FICHAS_OBRIGATORIAS_GOLDEN_SET:
        erros.extend(validar_ficha_tecnica(pasta_obs / f"{identificador}.md"))
    for identificador in FICHAS_OBRIGATORIAS_RAIOS:
        erros.extend(validar_ficha_tecnica(pasta_raios / f"{identificador}.md"))
    return erros
