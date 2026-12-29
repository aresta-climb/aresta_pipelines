# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Biblioteca para validação automatizada de cabeçalhos SPDX (`MPL-2.0`) no `aresta_pipelines`."""

from __future__ import annotations

import re
from pathlib import Path

PASTAS_IGNORADAS_SPDX: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".tmp",
        ".agents",
        "aresta_api",
        "dados",
        "dist",
        "build",
        "htmlcov",
    }
)

EXTENSOES_VALIDADAS_SPDX: frozenset[str] = frozenset({".py", ".yml", ".yaml", ".toml"})
ARQUIVOS_IGNORADOS_SPDX: frozenset[str] = frozenset({"uv.lock"})

_REGEX_LICENCA = re.compile(r"^#\s*SPDX-License-Identifier:\s*MPL-2\.0$")
_REGEX_COPYRIGHT = re.compile(
    r"^#\s*(?:SPDX-FileCopyrightText:\s*)?Copyright\s*\([Cc]\)\s*(\d{4})(?:-\d{4})?\s+Aresta\s+(?:Climb\s+)?Contributors$"
)


def possui_cabecalho_spdx_valido(conteudo: str) -> bool:
    """Verifica se há licença `MPL-2.0` e Copyright (`>= 2026`) nas 5 primeiras linhas."""
    linhas = [
        linha.strip()
        for linha in conteudo.lstrip("\ufeff").splitlines()[:5]
    ]
    tem_licenca = any(_REGEX_LICENCA.match(linha) for linha in linhas)
    match_copyright = next(
        (m for linha in linhas if (m := _REGEX_COPYRIGHT.match(linha)) is not None),
        None,
    )
    if not tem_licenca or match_copyright is None:
        return False
    return int(match_copyright.group(1)) >= 2026


def deve_ignorar_caminho_spdx(relativo: Path) -> bool:
    """Determina se um caminho relativo deve ser excluído da auditoria SPDX."""
    if any(parte in PASTAS_IGNORADAS_SPDX for parte in relativo.parts):
        return True
    return relativo.name in ARQUIVOS_IGNORADOS_SPDX


def validar_cabecalhos_spdx_repositorio(raiz: Path) -> list[str]:
    """Retorna os caminhos relativos (ordenados) sem cabeçalho SPDX `MPL-2.0` válido."""
    arquivos: list[Path] = []
    for caminho in sorted(raiz.rglob("*")):
        if not caminho.is_file():
            continue
        rel = caminho.relative_to(raiz)
        if deve_ignorar_caminho_spdx(rel):
            continue
        if caminho.suffix.lower() in EXTENSOES_VALIDADAS_SPDX:
            arquivos.append(caminho)

    if not arquivos:
        return ["Nenhum arquivo elegível encontrado para validação SPDX."]

    nao_conformes: list[str] = []
    for arq in arquivos:
        conteudo = arq.read_text(encoding="utf-8")
        if not possui_cabecalho_spdx_valido(conteudo):
            nao_conformes.append(arq.relative_to(raiz).as_posix())
    return sorted(nao_conformes)
