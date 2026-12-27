# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Teste-piloto rápido (amostra real de cada fonte + dryRun BigQuery 4 meses) do Recorte A.

Executa:
1. Validação da malha espacial do Recorte A (4.596 pontos -> 14 grades nativas).
2. INMET: 1 dia completo (`2026-11-20`, 24 h × todas estações) -> `dados/piloto/inmet`.
3. PARDIG-NRT: 1 dia completo (`2026-12-20`, 96 quadros de 15 min, Brasil inteiro) -> `dados/piloto/pardig_nrt`.
4. WeatherNext 3 BigQuery: `dryRun` ($0,00) para os 4 meses (`2026-09-01`..`2026-12-27`, `00/06/12/18Z`).
5. WeatherNext 3 GCS Zarr v3 ($0,00): rodada `2026-12-20 00Z` completa (23 variáveis, 168 h, 2.919 células)
   + checagem dos timestamps `BQ_picked_grid_0p1deg` das 4 rodadas do dia (`00/06/12/18Z`).
6. Open-Meteo S3 (`omfiles`): rodada `2026-12-20 1200Z` (comum aos 13 modelos) + contagem de rodadas/dia
   para projetar exatamente tempo e disco dos 4 meses.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, date, datetime

import httpx

from aresta_pipelines.coletores.inmet import ingerir_inmet_recorte
from aresta_pipelines.coletores.open_meteo_s3 import (
    coletar_dia_open_meteo,
    listar_rodadas_dia_s3,
)
from aresta_pipelines.coletores.pardig_nrt import coletar_dia_pardig_nrt
from aresta_pipelines.coletores.weathernext3_bq import executar_dry_run_weathernext_bq
from aresta_pipelines.coletores.weathernext3_gcs import (
    _obter_publicado_em_utc,
    _obter_token_adc,
    coletar_dia_weathernext3_gcs_async,
)
from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    DIA_PILOTO_PADRAO,
    DIR_PARQUET_MALHA,
    DIR_PILOTO,
    MODELOS_OPEN_METEO,
    garantir_diretorios_base,
)
from aresta_pipelines.malha.construtor_malha import construir_malha_recorte_a


async def executar_piloto() -> dict[str, object]:
    garantir_diretorios_base()
    resumo: dict[str, object] = {}

    # 1. Malha
    if not (DIR_PARQUET_MALHA / "pontos_recorte_a.parquet").exists():
        print("[1/6] Construindo malha espacial do Recorte A...", flush=True)
        resumo["malha"] = construir_malha_recorte_a()
    else:
        print("[1/6] Malha espacial já presente em dados/parquet/malha/.", flush=True)

    # 2. INMET (1 dia completo em 2026.zip -> 2026-11-20)
    print("[2/6] Piloto INMET (2026-11-20, 24 h completas)...", flush=True)
    t0 = time.perf_counter()
    res_inmet = ingerir_inmet_recorte(
        data_inicio=date(2026, 11, 20),
        data_fim=date(2026, 11, 20),
        dir_saida=DIR_PILOTO / "inmet",
        sobrescrever=True,
    )
    res_inmet["tempo_s"] = round(time.perf_counter() - t0, 2)
    resumo["inmet_piloto"] = res_inmet
    print(
        f"      INMET OK em {res_inmet['tempo_s']}s | {res_inmet.get('total_linhas')} linhas | "
        f"{res_inmet.get('tamanho_bytes', 0)/1e6:.2f} MB",
        flush=True,
    )

    # 3. PARDIG-NRT (1 dia completo, 96 quadros de 15 min, Brasil inteiro)
    print(f"[3/6] Piloto PARDIG-NRT ({DIA_PILOTO_PADRAO}, 96 quadros Brasil inteiro)...", flush=True)
    t0 = time.perf_counter()
    res_pardig = await coletar_dia_pardig_nrt(
        dia=DIA_PILOTO_PADRAO,
        dir_saida=DIR_PILOTO / "pardig_nrt",
        concorrencia=16,
        sobrescrever=True,
    )
    res_pardig["tempo_s"] = round(time.perf_counter() - t0, 2)
    resumo["pardig_piloto"] = res_pardig
    print(
        f"      PARDIG OK em {res_pardig['tempo_s']}s | quadros={res_pardig.get('quadros_ok')}/96 | "
        f"linhas>0={res_pardig.get('linhas_positivas')} | {res_pardig.get('tamanho_bytes', 0)/1e6:.2f} MB",
        flush=True,
    )

    # 4. BigQuery dryRun 4 meses (WeatherNext 3)
    print(
        f"[4/6] BigQuery dryRun WeatherNext 3 ({DATA_INICIO_RECORTE_A}..{DATA_FIM_RECORTE_A})...",
        flush=True,
    )
    t0 = time.perf_counter()
    res_bq = executar_dry_run_weathernext_bq(
        data_inicio=DATA_INICIO_RECORTE_A,
        data_fim=DATA_FIM_RECORTE_A,
    )
    res_bq["tempo_s"] = round(time.perf_counter() - t0, 2)
    resumo["weathernext3_bq_dryrun"] = res_bq
    print(
        f"      BQ dryRun OK em {res_bq['tempo_s']}s | "
        f"MULTIPOINT={res_bq['multipoint_recorte_a']['gib_processados']} GiB (teto sem clustering S2)",
        flush=True,
    )

    # 5. WeatherNext 3 via GCS Zarr v3 ($0,00) - rodada 00Z completa (23 vars, 168 h) + latências do dia
    print(
        f"[5/6] Piloto WeatherNext 3 GCS Zarr v3 ({DIA_PILOTO_PADRAO} 00Z, 23 vars, 168 h, $0,00)...",
        flush=True,
    )
    t0 = time.perf_counter()
    res_wn = await coletar_dia_weathernext3_gcs_async(
        dia=DIA_PILOTO_PADRAO,
        horas_utc=(0,),
        dir_saida=DIR_PILOTO / "weathernext_3",
        sobrescrever=False,
        concorrencia_http=48,
    )
    res_wn["tempo_s"] = round(time.perf_counter() - t0, 2)
    # Mede também as latências reais das 4 rodadas do dia via marcador BQ_picked_grid_0p1deg
    token = _obter_token_adc()
    headers = {"Authorization": f"Bearer {token}"}
    sem = asyncio.Semaphore(8)
    latencias_dia: dict[str, float | None] = {}
    async with httpx.AsyncClient(timeout=20.0) as cli:
        for h in (0, 6, 12, 18):
            init_dt = datetime(
                DIA_PILOTO_PADRAO.year, DIA_PILOTO_PADRAO.month, DIA_PILOTO_PADRAO.day, h, 0,
                tzinfo=UTC,
            )
            pub = await _obter_publicado_em_utc(cli, sem, headers, init_dt)
            latencias_dia[f"{h:02d}00Z"] = (
                round((pub - init_dt).total_seconds() / 3600.0, 2) if pub else None
            )
    res_wn["latencias_dia_h"] = latencias_dia
    resumo["weathernext3_gcs_piloto"] = res_wn
    print(
        f"      WN3 GCS (1 rodada 00Z) OK em {res_wn['tempo_s']}s | "
        f"linhas={res_wn.get('total_linhas')} | {res_wn.get('tamanho_bytes', 0)/1e6:.2f} MB | "
        f"latencias_dia_h={latencias_dia}",
        flush=True,
    )

    # 6. Open-Meteo S3 (todos os 13 modelos, rodada 1200Z + contagem de rodadas no dia)
    print(
        f"[6/6] Piloto Open-Meteo S3 ({DIA_PILOTO_PADRAO} 1200Z, todos os 13 modelos)...",
        flush=True,
    )
    res_om: dict[str, object] = {}
    async with httpx.AsyncClient(timeout=20.0) as cli_list:
        for spec in MODELOS_OPEN_METEO:
            rodadas_dia = await listar_rodadas_dia_s3(cli_list, spec.modelo_id, DIA_PILOTO_PADRAO)
            alvo = ("1200Z",) if "1200Z" in rodadas_dia else (rodadas_dia[0],)
            t0 = time.perf_counter()
            r = await coletar_dia_open_meteo(
                modelo_id=spec.modelo_id,
                dia=DIA_PILOTO_PADRAO,
                dir_saida=DIR_PILOTO / "open_meteo" / f"modelo={spec.modelo_id}",
                sobrescrever=True,
                concorrencia_ranges=64,
                rodadas_filtro=alvo,
            )
            r["tempo_s"] = round(time.perf_counter() - t0, 2)
            r["rodadas_no_dia"] = rodadas_dia
            r["rodada_testada"] = alvo[0]
            res_om[spec.modelo_id] = r
            print(
                f"      {spec.modelo_id:32s} | {r['tempo_s']:6.2f}s | runs_dia={len(rodadas_dia)} | "
                f"vars={r.get('variaveis'):2} | cel={r.get('celulas'):4} | "
                f"rede={r.get('bytes_rede_mb', 0):5.1f} MB | "
                f"lat_h={r.get('latencias_h')} | {r.get('tamanho_bytes', 0)/1e6:5.2f} MB/rodada",
                flush=True,
            )
    resumo["open_meteo_piloto"] = res_om

    arq_resumo = DIR_PILOTO / "resumo_piloto.json"
    arq_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumo completo salvo em: {arq_resumo}", flush=True)
    return resumo


if __name__ == "__main__":
    asyncio.run(executar_piloto())
