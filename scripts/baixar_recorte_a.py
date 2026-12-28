# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI do download completo e retomável do Recorte A."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from datetime import date

from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    FONTES_DYNAMICAL,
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
    parser.add_argument(
        "--fontes-dynamical",
        nargs="+",
        default=[f.fonte_id for f in FONTES_DYNAMICAL],
    )
    parser.add_argument("--inicio", default=DATA_INICIO_RECORTE_A.isoformat())
    parser.add_argument("--fim", default=DATA_FIM_RECORTE_A.isoformat())
    parser.add_argument("--workers-om", type=int, default=4)
    parser.add_argument("--workers-pardig", type=int, default=4)
    parser.add_argument("--workers-wn3", type=int, default=2)
    parser.add_argument(
        "--processos",
        type=int,
        default=4,
        help="Número de processos independentes em paralelo (cada um com seu event loop/Tokio).",
    )
    parser.add_argument(
        "--particao",
        default=None,
        help="Uso interno ou manual: partição i/N (ex.: 0/4). Implica execução em processo único.",
    )
    parser.add_argument(
        "--enderecos-locais",
        nargs="+",
        default=None,
        help="IPs locais opcionais para bind dos sockets por processo (ex.: IP Wi-Fi 6 e/ou Ethernet).",
    )
    args = parser.parse_args()

    if args.particao is None and args.processos > 1:
        filhos = []
        for i in range(args.processos):
            cmd = [
                sys.executable,
                "-u",
                __file__,
                "--fontes",
                *args.fontes,
                "--modelos",
                *args.modelos,
                "--fontes-dynamical",
                *args.fontes_dynamical,
                "--inicio",
                args.inicio,
                "--fim",
                args.fim,
                "--workers-om",
                str(args.workers_om),
                "--workers-pardig",
                str(args.workers_pardig),
                "--workers-wn3",
                str(args.workers_wn3),
                "--processos",
                "1",
                "--particao",
                f"{i}/{args.processos}",
            ]
            if args.enderecos_locais:
                ip_filho = args.enderecos_locais[i % len(args.enderecos_locais)]
                cmd.extend(["--enderecos-locais", ip_filho])
            filhos.append(subprocess.Popen(cmd))
        codigos = [p.wait() for p in filhos]
        if any(c != 0 for c in codigos):
            raise SystemExit(f"Falha em partição paralela: códigos de saída = {codigos}")
        return

    particao_str = args.particao or "0/1"
    idx_part, total_part = (int(p) for p in particao_str.split("/", 1))
    endereco_local = args.enderecos_locais[0] if args.enderecos_locais else None

    res = asyncio.run(
        executar_download_completo(
            fontes=tuple(args.fontes),
            modelos_open_meteo=tuple(args.modelos),
            inicio=date.fromisoformat(args.inicio),
            fim=date.fromisoformat(args.fim),
            workers_om=args.workers_om,
            workers_pardig=args.workers_pardig,
            workers_wn3=args.workers_wn3,
            particao_indice=idx_part,
            total_particoes=total_part,
            endereco_local=endereco_local,
            fontes_dynamical=tuple(args.fontes_dynamical),
        )
    )
    print(f"[PARTICAO {idx_part}/{total_part}] " + json.dumps(res, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
