# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI de validação física do teste-piloto via DuckDB."""

from __future__ import annotations

import json

from aresta_pipelines.auditoria.resumo_base import validar_sanidade_piloto

if __name__ == "__main__":
    print(json.dumps(validar_sanidade_piloto(), indent=2, ensure_ascii=False))
