# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI do teste-piloto de 1 dia do Recorte A."""

from __future__ import annotations

import asyncio
import json

from aresta_pipelines.auditoria.resumo_base import validar_sanidade_piloto
from aresta_pipelines.orquestrador import executar_piloto_recorte_a

if __name__ == "__main__":
    asyncio.run(executar_piloto_recorte_a())
    print("\n=== VALIDAÇÃO FÍSICA DUCKDB ===", flush=True)
    print(json.dumps(validar_sanidade_piloto(), indent=2, ensure_ascii=False), flush=True)
