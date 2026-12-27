# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Orquestrador retomável do piloto e do download completo do Recorte A.

Executa os downloads na ordem priorizada por risco de expiração:
1. Open-Meteo S3 (todos os 15 modelos globais, em ordem cronológica crescente a partir do dia mais antigo)
2. INMET horário (`2026.zip`) + CEMADEN manual (se presentes em `dados/brutos/cemaden_manual/`)
3. PARDIG-NRT (`0,10°`, 15 min, recorte Brasil inteiro)
4. WeatherNext 3 via GCS Zarr v3 (`168 h` nas rodadas `00/06/12/18Z` + `48 h` nas 20 horárias)
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import httpx

from aresta_pipelines.coletores.cemaden_csv import ingerir_csvs_manuais_cemaden
from aresta_pipelines.coletores.inmet import ingerir_inmet_recorte
from aresta_pipelines.coletores.open_meteo_s3 import (
    coletar_dia_open_meteo,
    listar_rodadas_dia_s3,
)
from aresta_pipelines.coletores.pardig_nrt import coletar_dia_pardig_nrt
from aresta_pipelines.coletores.weathernext3_gcs import (
    coletar_dia_weathernext3_gcs_async,
    obter_token_adc,
)
from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    DIA_PILOTO_PADRAO,
    DIR_DADOS,
    HORIZONTE_ANALISE_HORAS,
    HORIZONTE_INTERMEDIARIO_WN3_HORAS,
    MAPA_MODELOS_OPEN_METEO,
    MODELOS_OPEN_METEO,
    URL_OPENMETEO_S3,
    URL_PARDIG_NRT_BASE,
    URL_WEATHERNEXT_SPATIAL_META,
    URL_WEATHERNEXT_STATS_BASE,
    VARIAVEIS_WEATHERNEXT_3,
    garantir_diretorios_base,
)

ORDEM_FONTES_PADRAO: tuple[str, ...] = (
    "open_meteo",
    "inmet",
    "cemaden",
    "pardig",
    "weathernext",
)


def iterar_dias(inicio: date, fim: date) -> list[date]:
    """Retorna lista ordenada de datas inclusivas entre `inicio` e `fim`."""
    dias: list[date] = []
    atual = inicio
    while atual <= fim:
        dias.append(atual)
        atual += timedelta(days=1)
    return dias


def intervalo_efetivo_modelo(
    modelo_id: str,
    inicio: date,
    fim: date,
) -> tuple[date, date]:
    """Limita `[inicio, fim]` à janela real de disponibilidade conhecida de um modelo Open-Meteo."""
    spec = MAPA_MODELOS_OPEN_METEO[modelo_id]
    d0 = max(inicio, spec.data_inicio_conhecida)
    d1 = min(fim, spec.data_fim_conhecida) if spec.data_fim_conhecida else fim
    return d0, d1


async def executar_piloto_recorte_a(
    raiz_dados: Path = DIR_DADOS,
    dia_piloto: date = DIA_PILOTO_PADRAO,
    dia_inmet: date = date(2026, 11, 20),
    dia_dwd_icon: date = date(2026, 11, 20),
    modelos_ids: tuple[str, ...] | None = None,
    horas_wn3: tuple[int, ...] = (0, 1),
    variaveis_wn3: tuple[str, ...] = VARIAVEIS_WEATHERNEXT_3,
    total_quadros_pardig: int = 96,
    url_base_s3: str = URL_OPENMETEO_S3,
    url_pardig_base: str = URL_PARDIG_NRT_BASE,
    url_wn3_stats: str = URL_WEATHERNEXT_STATS_BASE,
    url_wn3_spatial: str = URL_WEATHERNEXT_SPATIAL_META,
    provedor_token: Callable[[], str] = obter_token_adc,
    sobrescrever: bool = True,
) -> dict[str, object]:
    """Executa o teste-piloto de 1 dia em todas as fontes gravando em `raiz_dados/piloto/`."""
    garantir_diretorios_base(raiz_dados)
    dir_piloto = raiz_dados / "piloto"
    dir_malha = raiz_dados / "parquet" / "malha" / "celulas_por_modelo"
    modelos_alvo = modelos_ids or tuple(m.modelo_id for m in MODELOS_OPEN_METEO)

    resumo: dict[str, object] = {}

    # 1. INMET (1 dia completo dentro de 2026.zip)
    t0 = time.perf_counter()
    res_inmet = ingerir_inmet_recorte(
        data_inicio=dia_inmet,
        data_fim=dia_inmet,
        caminho_zip=raiz_dados / "brutos" / "inmet" / "2026.zip",
        dir_saida=dir_piloto / "inmet",
        sobrescrever=sobrescrever,
    )
    res_inmet["tempo_s"] = round(time.perf_counter() - t0, 2)
    resumo["inmet"] = res_inmet

    # 2. PARDIG-NRT (Brasil inteiro)
    t0 = time.perf_counter()
    res_pardig = await coletar_dia_pardig_nrt(
        dia=dia_piloto,
        dir_saida=dir_piloto / "pardig_nrt",
        sobrescrever=sobrescrever,
        url_base=url_pardig_base,
        total_quadros=total_quadros_pardig,
    )
    res_pardig["tempo_s"] = round(time.perf_counter() - t0, 2)
    resumo["pardig_nrt"] = res_pardig

    # 3. WeatherNext 3 GCS (1 rodada principal 168 h + 1 rodada horária 48 h)
    t0 = time.perf_counter()
    res_wn3 = await coletar_dia_weathernext3_gcs_async(
        dia=dia_piloto,
        horas_utc=horas_wn3,
        horizonte_principal_h=HORIZONTE_ANALISE_HORAS,
        horizonte_intermediario_h=HORIZONTE_INTERMEDIARIO_WN3_HORAS,
        variaveis=variaveis_wn3,
        caminho_celulas=dir_malha / "weathernext_3.parquet",
        dir_saida=dir_piloto / "weathernext_3",
        sobrescrever=sobrescrever,
        url_stats_base=url_wn3_stats,
        url_spatial_meta=url_wn3_spatial,
        provedor_token=provedor_token,
    )
    res_wn3["tempo_s"] = round(time.perf_counter() - t0, 2)
    resumo["weathernext_3"] = res_wn3

    # 4. Todos os 15 modelos globais Open-Meteo S3
    res_om: dict[str, object] = {}
    async with httpx.AsyncClient(timeout=20.0) as cli_list:
        for modelo_id in modelos_alvo:
            dia_m = dia_dwd_icon if modelo_id == "dwd_icon" else dia_piloto
            rodadas_dia = await listar_rodadas_dia_s3(
                cli_list, modelo_id, dia_m, url_base_s3=url_base_s3
            )
            alvo = ("1200Z",) if "1200Z" in rodadas_dia else (rodadas_dia[0],)
            t0 = time.perf_counter()
            r = await coletar_dia_open_meteo(
                modelo_id=modelo_id,
                dia=dia_m,
                caminho_celulas=dir_malha / f"{modelo_id}.parquet",
                dir_saida=dir_piloto / "open_meteo" / f"modelo={modelo_id}",
                sobrescrever=sobrescrever,
                rodadas_filtro=alvo,
                url_base_s3=url_base_s3,
            )
            r["tempo_s"] = round(time.perf_counter() - t0, 2)
            r["rodadas_no_dia"] = rodadas_dia
            res_om[modelo_id] = r
            print(
                f"  [PILOTO OM] {modelo_id:32s} ({dia_m}) | {r['tempo_s']:5.2f}s | "
                f"vars={r.get('variaveis')} | cel={r.get('celulas')} | "
                f"lat_h={r.get('latencias_h')} | {r.get('tamanho_bytes', 0)/1e6:5.2f} MB",
                flush=True,
            )
    resumo["open_meteo"] = res_om

    arq_resumo = dir_piloto / "resumo_piloto.json"
    arq_resumo.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumo


async def executar_download_completo(
    fontes: tuple[str, ...] = ORDEM_FONTES_PADRAO,
    modelos_open_meteo: tuple[str, ...] | None = None,
    inicio: date = DATA_INICIO_RECORTE_A,
    fim: date = DATA_FIM_RECORTE_A,
    raiz_dados: Path = DIR_DADOS,
    horas_wn3: tuple[int, ...] = tuple(range(24)),
    variaveis_wn3: tuple[str, ...] = VARIAVEIS_WEATHERNEXT_3,
    total_quadros_pardig: int = 96,
    url_base_s3: str = URL_OPENMETEO_S3,
    url_pardig_base: str = URL_PARDIG_NRT_BASE,
    url_wn3_stats: str = URL_WEATHERNEXT_STATS_BASE,
    url_wn3_spatial: str = URL_WEATHERNEXT_SPATIAL_META,
    provedor_token: Callable[[], str] = obter_token_adc,
    concorrencia_modelos_om: int = 3,
) -> dict[str, object]:
    """Executa o download completo e retomável na ordem: Open-Meteo -> INMET/CEMADEN -> PARDIG -> WN3."""
    garantir_diretorios_base(raiz_dados)
    dir_malha = raiz_dados / "parquet" / "malha" / "celulas_por_modelo"
    dir_obs = raiz_dados / "parquet" / "observacoes"
    dir_prev = raiz_dados / "parquet" / "previsoes"
    modelos_alvo = modelos_open_meteo or tuple(m.modelo_id for m in MODELOS_OPEN_METEO)
    relatorio: dict[str, object] = {}

    # 1. Open-Meteo S3 primeiro, dia a dia do mais antigo para o mais recente (blindagem contra expiração)
    if "open_meteo" in fontes:
        dias_om = iterar_dias(inicio, fim)
        contagem_om: dict[str, int] = {m: 0 for m in modelos_alvo}
        sem_om = asyncio.Semaphore(concorrencia_modelos_om)

        async def _baixar_modelo_dia(dia_alvo: date, modelo_id: str) -> None:
            async with sem_om:
                t0 = time.perf_counter()
                r = await coletar_dia_open_meteo(
                    modelo_id=modelo_id,
                    dia=dia_alvo,
                    caminho_celulas=dir_malha / f"{modelo_id}.parquet",
                    dir_saida=dir_prev / "open_meteo" / f"modelo={modelo_id}",
                    concorrencia_ranges=32,
                    url_base_s3=url_base_s3,
                )
                if r["status"] == "ok":
                    contagem_om[modelo_id] += 1
                    print(
                        f"  [OM {dia_alvo}] {modelo_id:30s} | {time.perf_counter()-t0:5.1f}s | "
                        f"runs={r.get('rodadas')} | {r.get('tamanho_bytes', 0)/1e6:5.2f} MB",
                        flush=True,
                    )

        for dia in dias_om:
            elegiveis = [
                m
                for m in modelos_alvo
                if (
                    intervalo_efetivo_modelo(m, inicio, fim)[0]
                    <= dia
                    <= intervalo_efetivo_modelo(m, inicio, fim)[1]
                )
            ]
            if elegiveis:
                await asyncio.gather(*(_baixar_modelo_dia(dia, m) for m in elegiveis))
        relatorio["open_meteo"] = contagem_om

    # 2. INMET horário
    if "inmet" in fontes:
        relatorio["inmet"] = ingerir_inmet_recorte(
            data_inicio=inicio,
            data_fim=fim,
            caminho_zip=raiz_dados / "brutos" / "inmet" / "2026.zip",
            dir_saida=dir_obs / "inmet",
        )

    # 3. CEMADEN manual (se o usuário já tiver colocado arquivos em cemaden_manual/)
    if "cemaden" in fontes:
        relatorio["cemaden"] = ingerir_csvs_manuais_cemaden(
            dir_entrada=raiz_dados / "brutos" / "cemaden_manual",
            dir_saida=dir_obs / "cemaden",
        )

    # 4. PARDIG-NRT (Brasil inteiro)
    if "pardig" in fontes:
        dias = iterar_dias(inicio, fim)
        baixados = 0
        for i, dia in enumerate(dias, 1):
            t0 = time.perf_counter()
            r = await coletar_dia_pardig_nrt(
                dia=dia,
                dir_saida=dir_obs / "pardig_nrt",
                url_base=url_pardig_base,
                total_quadros=total_quadros_pardig,
            )
            if r["status"] == "ok":
                baixados += 1
                print(
                    f"  [PARDIG {i:3d}/{len(dias)}] {dia} | {time.perf_counter()-t0:5.1f}s | "
                    f"q={r.get('quadros_ok')}/{total_quadros_pardig} | {r.get('tamanho_bytes', 0)/1e6:.2f} MB",
                    flush=True,
                )
        relatorio["pardig"] = {"dias_baixados": baixados}

    # 5. WeatherNext 3 GCS Zarr v3 (168 h principais + 48 h horárias)
    if "weathernext" in fontes:
        dias = iterar_dias(inicio, fim)
        baixados_wn = 0
        for i, dia in enumerate(dias, 1):
            t0 = time.perf_counter()
            r = await coletar_dia_weathernext3_gcs_async(
                dia=dia,
                horas_utc=horas_wn3,
                variaveis=variaveis_wn3,
                caminho_celulas=dir_malha / "weathernext_3.parquet",
                dir_saida=dir_prev / "weathernext_3" / "resolucao=0p1",
                url_stats_base=url_wn3_stats,
                url_spatial_meta=url_wn3_spatial,
                provedor_token=provedor_token,
            )
            if r["status"] == "ok":
                baixados_wn += 1
                print(
                    f"  [WN3    {i:3d}/{len(dias)}] {dia} | {time.perf_counter()-t0:5.1f}s | "
                    f"runs={r.get('rodadas')} | {r.get('tamanho_bytes', 0)/1e6:.2f} MB",
                    flush=True,
                )
        relatorio["weathernext"] = {"dias_baixados": baixados_wn}

    return relatorio
