# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Orquestrador retomável e idempotente para download completo do Recorte A (4 meses).

Cada partição diária/mensal é gravada atomicamente via `.tmp` -> `.parquet`. Interrupções podem
ser retomadas executando exatamente o mesmo comando sem re-baixar partições já concluídas.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from datetime import date, timedelta

from aresta_pipelines.coletores.cemaden_csv import ingerir_csvs_manuais_cemaden
from aresta_pipelines.coletores.inmet import ingerir_inmet_recorte
from aresta_pipelines.coletores.open_meteo_s3 import coletar_dia_open_meteo
from aresta_pipelines.coletores.pardig_nrt import coletar_dia_pardig_nrt
from aresta_pipelines.coletores.weathernext3_gcs import coletar_dia_weathernext3_gcs_async
from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    DIR_PARQUET_MALHA,
    MODELOS_OPEN_METEO,
    garantir_diretorios_base,
)
from aresta_pipelines.malha.construtor_malha import construir_malha_recorte_a


def _iterar_dias(inicio: date, fim: date) -> list[date]:
    dias: list[date] = []
    atual = inicio
    while atual <= fim:
        dias.append(atual)
        atual += timedelta(days=1)
    return dias


async def executar_download(fontes: list[str], modelos_om: list[str], inicio: date, fim: date) -> None:
    garantir_diretorios_base()
    if not (DIR_PARQUET_MALHA / "pontos_recorte_a.parquet").exists():
        print("Construindo malha espacial do Recorte A...", flush=True)
        construir_malha_recorte_a()

    dias = _iterar_dias(inicio, fim)

    if "inmet" in fontes:
        print(f"=== INMET ({inicio}..{fim}) ===", flush=True)
        print(ingerir_inmet_recorte(data_inicio=inicio, data_fim=fim), flush=True)

    if "cemaden" in fontes:
        print("=== CEMADEN (CSVs manuais em dados/brutos/cemaden_manual/) ===", flush=True)
        print(ingerir_csvs_manuais_cemaden(), flush=True)

    if "pardig" in fontes:
        print(f"=== PARDIG-NRT ({len(dias)} dias, Brasil inteiro) ===", flush=True)
        for i, dia in enumerate(dias, 1):
            t0 = time.perf_counter()
            r = await coletar_dia_pardig_nrt(dia=dia, concorrencia=16)
            if r["status"] != "ja_existente":
                print(
                    f"  [PARDIG {i:3d}/{len(dias)}] {dia} | {time.perf_counter()-t0:5.1f}s | "
                    f"q={r.get('quadros_ok')}/96 | {r.get('tamanho_bytes',0)/1e6:.2f} MB",
                    flush=True,
                )

    if "weathernext" in fontes:
        print(f"=== WeatherNext 3 GCS Zarr v3 ({len(dias)} dias, $0,00) ===", flush=True)
        for i, dia in enumerate(dias, 1):
            t0 = time.perf_counter()
            r = await coletar_dia_weathernext3_gcs_async(dia=dia, concorrencia_http=48)
            if r["status"] != "ja_existente":
                print(
                    f"  [WN3    {i:3d}/{len(dias)}] {dia} | {time.perf_counter()-t0:5.1f}s | "
                    f"runs={r.get('rodadas')} | {r.get('tamanho_bytes',0)/1e6:.2f} MB",
                    flush=True,
                )

    if "open_meteo" in fontes:
        # Processa do dia mais antigo para o mais novo para proteger contra expiração da janela S3 (~95 dias)
        for modelo_id in modelos_om:
            print(f"=== Open-Meteo S3: {modelo_id} ({len(dias)} dias) ===", flush=True)
            for i, dia in enumerate(dias, 1):
                t0 = time.perf_counter()
                r = await coletar_dia_open_meteo(modelo_id=modelo_id, dia=dia, concorrencia_ranges=48)
                if r["status"] not in ("ja_existente", "sem_rodadas"):
                    print(
                        f"  [{modelo_id:24s} {i:3d}/{len(dias)}] {dia} | "
                        f"{time.perf_counter()-t0:5.1f}s | runs={r.get('rodadas')} | "
                        f"{r.get('tamanho_bytes',0)/1e6:.2f} MB",
                        flush=True,
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download retomável do Recorte A em Parquet (zstd).")
    parser.add_argument(
        "--fontes",
        nargs="+",
        default=["inmet", "cemaden", "pardig", "weathernext", "open_meteo"],
        choices=["inmet", "cemaden", "pardig", "weathernext", "open_meteo"],
    )
    parser.add_argument(
        "--modelos",
        nargs="+",
        default=[m.modelo_id for m in MODELOS_OPEN_METEO],
        help="Subconjunto de modelos Open-Meteo a baixar.",
    )
    parser.add_argument("--inicio", default=DATA_INICIO_RECORTE_A.isoformat())
    parser.add_argument("--fim", default=DATA_FIM_RECORTE_A.isoformat())
    args = parser.parse_args()

    asyncio.run(
        executar_download(
            fontes=args.fontes,
            modelos_om=args.modelos,
            inicio=date.fromisoformat(args.inicio),
            fim=date.fromisoformat(args.fim),
        )
    )


if __name__ == "__main__":
    main()
