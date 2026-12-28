# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI do download completo e retomável do Recorte A."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import date

from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    MODELOS_OPEN_METEO,
)
from aresta_pipelines.orquestrador import ORDEM_FONTES_PADRAO, executar_download_completo


def main() -> None:
    parser = argparse.ArgumentParser(description="Download retomável do Recorte A em Parquet (zstd).")
    parser.add_argument(
        "--fontes",
        nargs="+",
        default=list(ORDEM_FONTES_PADRAO),
        choices=list(ORDEM_FONTES_PADRAO),
    )
    parser.add_argument(
        "--modelos",
        nargs="+",
        default=[m.modelo_id for m in MODELOS_OPEN_METEO],
    )
    parser.add_argument("--inicio", default=DATA_INICIO_RECORTE_A.isoformat())
    parser.add_argument("--fim", default=DATA_FIM_RECORTE_A.isoformat())
    parser.add_argument("--workers-om", type=int, default=10)
    parser.add_argument("--workers-pardig", type=int, default=8)
    parser.add_argument("--workers-wn3", type=int, default=4)
    args = parser.parse_args()

    res = asyncio.run(
        executar_download_completo(
            fontes=tuple(args.fontes),
            modelos_open_meteo=tuple(args.modelos),
            inicio=date.fromisoformat(args.inicio),
            fim=date.fromisoformat(args.fim),
            workers_om=args.workers_om,
            workers_pardig=args.workers_pardig,
            workers_wn3=args.workers_wn3,
        )
    )
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
