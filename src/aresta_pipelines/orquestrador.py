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
import contextlib
import json
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import httpx

from aresta_pipelines.coletores.cemaden_csv import ingerir_csvs_manuais_cemaden
from aresta_pipelines.coletores.dynamical_zarr import (
    abrir_grupo_icechunk_http,
    coletar_dia_previsao_dynamical,
    coletar_mes_observacao_dynamical,
)
from aresta_pipelines.coletores.goes19_glm import coletar_dia_goes19_glm
from aresta_pipelines.coletores.inmet import ingerir_inmet_recorte
from aresta_pipelines.coletores.inpe_merge import coletar_dia_inpe_merge
from aresta_pipelines.coletores.open_meteo_s3 import (
    coletar_dia_open_meteo,
    listar_rodadas_dia_s3,
)
from aresta_pipelines.coletores.pardig_nrt import coletar_dia_pardig_nrt
from aresta_pipelines.coletores.tunel_local_http import TunelConnectLocal
from aresta_pipelines.coletores.weathernext3_gcs import (
    coletar_dia_weathernext3_gcs_async,
    obter_token_adc,
)
from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    DIA_PILOTO_PADRAO,
    DIR_DADOS,
    FONTES_DYNAMICAL,
    HORIZONTE_ANALISE_HORAS,
    HORIZONTE_INTERMEDIARIO_WN3_HORAS,
    MAPA_FONTES_DYNAMICAL,
    MAPA_MODELOS_OPEN_METEO,
    MAPA_MODELOS_OPEN_METEO_CONVECTIVO,
    MODELOS_OPEN_METEO,
    URL_GOES19_S3,
    URL_INPE_MERGE_HOURLY,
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
    "open_meteo_convectivo",
    "dynamical_obs",
    "dynamical_previsoes",
    "goes19_glm",
    "inpe_merge",
)

# Modelos mais pesados iniciam primeiro em cada dia para evitar cauda ociosa no pool
_PRIORIDADE_PESO_OM: dict[str, int] = {
    "ecmwf_ifs": 0,
    "ukmo_global_deterministic_10km": 1,
    "ncep_gfs013": 2,
    "dwd_icon": 3,
    "cma_grapes_global": 4,
    "cmc_gem_gdps_15km": 5,
    "ecmwf_ifs025": 6,
    "meteofrance_arpege_world025": 7,
    "dwd_icon_global_native": 8,
    "ecmwf_aifs025_single": 9,
    "ncep_gfs025": 10,
    "ncep_aigfs025": 11,
    "ncep_hgefs025_ensemble_mean": 12,
    "dwd_aicon_global_native": 13,
    "jma_gsm": 14,
}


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
    workers_om: int = 12,
    workers_pardig: int = 8,
    workers_wn3: int = 4,
    particao_indice: int = 0,
    total_particoes: int = 1,
    endereco_local: str | None = None,
    fontes_dynamical: tuple[str, ...] | None = None,
    abridor_zarr: Callable[..., object] = abrir_grupo_icechunk_http,
    url_goes19_s3: str = URL_GOES19_S3,
    horas_glm: tuple[int, ...] = tuple(range(24)),
    url_inpe_merge: str = URL_INPE_MERGE_HOURLY,
    horas_inpe_merge: tuple[int, ...] = tuple(range(24)),
) -> dict[str, object]:
    """Executa o download completo e retomável na ordem: Open-Meteo -> INMET/CEMADEN -> PARDIG -> WN3.

    Usa fila assíncrona deslizante (sem barreira por dia) no mesmo event loop — compatível com o
    runtime Tokio interno do `OmFileReaderAsync` — e suporta particionamento determinístico
    (`particao_indice`/`total_particoes`) para escalar em múltiplos processos independentes.
    """
    if not (0 <= particao_indice < total_particoes):
        raise ValueError(
            f"Partição inválida: indice={particao_indice}, total={total_particoes}"
        )
    garantir_diretorios_base(raiz_dados)
    dir_malha = raiz_dados / "parquet" / "malha" / "celulas_por_modelo"
    dir_obs = raiz_dados / "parquet" / "observacoes"
    dir_prev = raiz_dados / "parquet" / "previsoes"
    modelos_alvo = modelos_open_meteo or tuple(m.modelo_id for m in MODELOS_OPEN_METEO)
    relatorio: dict[str, object] = {}

    # 1. Open-Meteo S3 primeiro em fila cronológica única (sem barreira por dia, dias mais antigos antes)
    if "open_meteo" in fontes:
        modelos_ordenados = sorted(modelos_alvo, key=lambda m: _PRIORIDADE_PESO_OM.get(m, 99))
        tarefas_om: list[tuple[date, str]] = [
            (dia, modelo_id)
            for dia in iterar_dias(inicio, fim)
            for modelo_id in modelos_ordenados
            if (
                intervalo_efetivo_modelo(modelo_id, inicio, fim)[0]
                <= dia
                <= intervalo_efetivo_modelo(modelo_id, inicio, fim)[1]
            )
        ][particao_indice::total_particoes]

        sem_om = asyncio.Semaphore(workers_om)

        async def _worker_om(dia_alvo: date, modelo_id: str) -> tuple[str, str]:
            async with sem_om:
                t0 = time.perf_counter()
                r = await coletar_dia_open_meteo(
                    modelo_id=modelo_id,
                    dia=dia_alvo,
                    caminho_celulas=dir_malha / f"{modelo_id}.parquet",
                    dir_saida=dir_prev / "open_meteo" / f"modelo={modelo_id}",
                    concorrencia_ranges=48,
                    url_base_s3=url_base_s3,
                    endereco_local=endereco_local,
                )
                if r["status"] == "ok":
                    print(
                        f"  [OM {dia_alvo}] {modelo_id:30s} | {time.perf_counter()-t0:5.1f}s | "
                        f"runs={r.get('rodadas')} | {r.get('tamanho_bytes', 0)/1e6:5.2f} MB",
                        flush=True,
                    )
                return modelo_id, str(r["status"])

        contagem_om: dict[str, int] = {m: 0 for m in modelos_alvo}
        for modelo_id, st in await asyncio.gather(
            *(_worker_om(d, m) for d, m in tarefas_om)
        ):
            if st == "ok":
                contagem_om[modelo_id] += 1
        relatorio["open_meteo"] = contagem_om

    # 2. INMET horário (somente na partição 0 para evitar colisão de escrita entre processos)
    if "inmet" in fontes and particao_indice == 0:
        relatorio["inmet"] = ingerir_inmet_recorte(
            data_inicio=inicio,
            data_fim=fim,
            caminho_zip=raiz_dados / "brutos" / "inmet" / "2026.zip",
            dir_saida=dir_obs / "inmet",
        )

    # 3. CEMADEN manual (somente na partição 0)
    if "cemaden" in fontes and particao_indice == 0:
        relatorio["cemaden"] = ingerir_csvs_manuais_cemaden(
            dir_entrada=raiz_dados / "brutos" / "cemaden_manual",
            dir_saida=dir_obs / "cemaden",
        )

    # 4. PARDIG-NRT (Brasil inteiro) em paralelo por dia
    if "pardig" in fontes:
        dias_pardig = list(enumerate(iterar_dias(inicio, fim), 1))[
            particao_indice::total_particoes
        ]
        total_p = len(iterar_dias(inicio, fim))
        sem_p = asyncio.Semaphore(workers_pardig)

        async def _worker_pardig(idx: int, dia_alvo: date) -> str:
            async with sem_p:
                t0 = time.perf_counter()
                r = await coletar_dia_pardig_nrt(
                    dia=dia_alvo,
                    dir_saida=dir_obs / "pardig_nrt",
                    url_base=url_pardig_base,
                    total_quadros=total_quadros_pardig,
                    endereco_local=endereco_local,
                )
                if r["status"] == "ok":
                    print(
                        f"  [PARDIG {idx:3d}/{total_p}] {dia_alvo} | {time.perf_counter()-t0:5.1f}s | "
                        f"q={r.get('quadros_ok')}/{total_quadros_pardig} | {r.get('tamanho_bytes', 0)/1e6:.2f} MB",
                        flush=True,
                    )
                return str(r["status"])

        resultados_p = await asyncio.gather(
            *(_worker_pardig(idx, dia_alvo) for idx, dia_alvo in dias_pardig)
        )
        relatorio["pardig"] = {"dias_baixados": sum(1 for st in resultados_p if st == "ok")}

    # 5. WeatherNext 3 GCS Zarr v3 (168 h principais + 48 h horárias) em paralelo por dia e rodada
    if "weathernext" in fontes:
        dias_wn = list(enumerate(iterar_dias(inicio, fim), 1))[
            particao_indice::total_particoes
        ]
        total_wn = len(iterar_dias(inicio, fim))
        sem_wn = asyncio.Semaphore(workers_wn3)

        async def _worker_wn3(idx: int, dia_alvo: date) -> str:
            async with sem_wn:
                t0 = time.perf_counter()
                r = await coletar_dia_weathernext3_gcs_async(
                    dia=dia_alvo,
                    horas_utc=horas_wn3,
                    variaveis=variaveis_wn3,
                    caminho_celulas=dir_malha / "weathernext_3.parquet",
                    dir_saida=dir_prev / "weathernext_3" / "resolucao=0p1",
                    url_stats_base=url_wn3_stats,
                    url_spatial_meta=url_wn3_spatial,
                    provedor_token=provedor_token,
                    endereco_local=endereco_local,
                )
                if r["status"] == "ok":
                    print(
                        f"  [WN3    {idx:3d}/{total_wn}] {dia_alvo} | {time.perf_counter()-t0:5.1f}s | "
                        f"runs={r.get('rodadas')} | {r.get('tamanho_bytes', 0)/1e6:.2f} MB",
                        flush=True,
                    )
                return str(r["status"])

        resultados_wn = await asyncio.gather(
            *(_worker_wn3(idx, dia_alvo) for idx, dia_alvo in dias_wn)
        )
        relatorio["weathernext"] = {
            "dias_baixados": sum(1 for st in resultados_wn if st == "ok")
        }

    # 6. Variáveis extras de convecção / risco de raios no Open-Meteo (CAPE, CIN, LI, weather_code)
    if "open_meteo_convectivo" in fontes:
        specs_conv = [
            MAPA_MODELOS_OPEN_METEO_CONVECTIVO[m]
            for m in modelos_alvo
            if m in MAPA_MODELOS_OPEN_METEO_CONVECTIVO
        ]
        tarefas_conv = [
            (dia, spec)
            for dia in iterar_dias(inicio, fim)
            for spec in specs_conv
            if (
                max(inicio, spec.data_inicio_conhecida)
                <= dia
                <= (min(fim, spec.data_fim_conhecida) if spec.data_fim_conhecida else fim)
            )
        ][particao_indice::total_particoes]

        sem_conv = asyncio.Semaphore(workers_om)

        async def _worker_conv(dia_alvo: date, spec) -> tuple[str, str]:
            async with sem_conv:
                t0 = time.perf_counter()
                r = await coletar_dia_open_meteo(
                    modelo_id=spec.modelo_id,
                    dia=dia_alvo,
                    caminho_celulas=dir_malha / f"{spec.modelo_id}.parquet",
                    dir_saida=dir_prev / "open_meteo_convectivo" / f"modelo={spec.modelo_id}",
                    concorrencia_ranges=48,
                    url_base_s3=url_base_s3,
                    especificacao_override=spec,
                    endereco_local=endereco_local,
                )
                if r["status"] == "ok":
                    print(
                        f"  [OM-CONV {dia_alvo}] {spec.modelo_id:28s} | {time.perf_counter()-t0:5.1f}s | "
                        f"vars={r.get('variaveis')} | {r.get('tamanho_bytes', 0)/1e6:5.2f} MB",
                        flush=True,
                    )
                return spec.modelo_id, str(r["status"])

        cont_conv: dict[str, int] = {s.modelo_id: 0 for s in specs_conv}
        for mid, st in await asyncio.gather(*(_worker_conv(d, s) for d, s in tarefas_conv)):
            if st == "ok":
                cont_conv[mid] += 1
        relatorio["open_meteo_convectivo"] = cont_conv

    # 7 e 8. Observações e Ensembles/Determinísticos Dynamical.org (com túnel proxy_url opcional)
    dyn_alvo = fontes_dynamical or tuple(f.fonte_id for f in FONTES_DYNAMICAL)
    usar_dyn = "dynamical_obs" in fontes or "dynamical_previsoes" in fontes
    cm_tunel = (
        TunelConnectLocal(endereco_local)
        if (usar_dyn and endereco_local)
        else contextlib.nullcontext()
    )
    with cm_tunel as tunel_dyn:
        proxy_dyn = tunel_dyn.url_proxy if tunel_dyn is not None else None

        if "dynamical_obs" in fontes:
            specs_obs = [
                MAPA_FONTES_DYNAMICAL[fid]
                for fid in dyn_alvo
                if fid in MAPA_FONTES_DYNAMICAL and MAPA_FONTES_DYNAMICAL[fid].tipo == "observacao"
            ]
            meses_unicos = sorted({(d.year, d.month) for d in iterar_dias(inicio, fim)})
            tarefas_obs = [(spec, ano, mes) for spec in specs_obs for ano, mes in meses_unicos][
                particao_indice::total_particoes
            ]
            grupos_obs: dict[str, object] = {}
            cont_obs: dict[str, int] = {s.fonte_id: 0 for s in specs_obs}
            for spec, ano, mes in tarefas_obs:
                if spec.fonte_id not in grupos_obs:
                    grupos_obs[spec.fonte_id] = abridor_zarr(spec.url_icechunk, proxy_url=proxy_dyn)
                t0 = time.perf_counter()
                r = coletar_mes_observacao_dynamical(
                    fonte_id=spec.fonte_id,
                    ano=ano,
                    mes=mes,
                    data_inicio=max(inicio, spec.data_inicio_alvo),
                    data_fim=min(fim, spec.data_fim_alvo),
                    dir_saida=dir_obs / spec.fonte_id,
                    grupo=grupos_obs[spec.fonte_id],
                )
                if r["status"] == "ok":
                    cont_obs[spec.fonte_id] += 1
                    print(
                        f"  [DYN-OBS {ano:04d}-{mes:02d}] {spec.fonte_id:24s} | {time.perf_counter()-t0:5.1f}s | "
                        f"q={r.get('quadros')} | pos={r.get('linhas_positivas')} | "
                        f"{r.get('tamanho_bytes', 0)/1e6:.2f} MB",
                        flush=True,
                    )
            relatorio["dynamical_obs"] = cont_obs

        if "dynamical_previsoes" in fontes:
            specs_prev = [
                MAPA_FONTES_DYNAMICAL[fid]
                for fid in dyn_alvo
                if fid in MAPA_FONTES_DYNAMICAL and MAPA_FONTES_DYNAMICAL[fid].tipo != "observacao"
            ]
            tarefas_dp = [
                (spec, dia)
                for spec in specs_prev
                for dia in iterar_dias(
                    max(inicio, spec.data_inicio_alvo), min(fim, spec.data_fim_alvo)
                )
            ][particao_indice::total_particoes]
            grupos_prev: dict[str, object] = {}
            cont_dp: dict[str, int] = {s.fonte_id: 0 for s in specs_prev}
            for spec, dia in tarefas_dp:
                if spec.fonte_id not in grupos_prev:
                    grupos_prev[spec.fonte_id] = abridor_zarr(
                        spec.url_icechunk, proxy_url=proxy_dyn
                    )
                t0 = time.perf_counter()
                r = coletar_dia_previsao_dynamical(
                    fonte_id=spec.fonte_id,
                    dia=dia,
                    caminho_celulas=dir_malha / "ecmwf_ifs025.parquet",
                    dir_saida=dir_prev / "dynamical" / f"modelo={spec.fonte_id}",
                    grupo=grupos_prev[spec.fonte_id],
                )
                if r["status"] == "ok":
                    cont_dp[spec.fonte_id] += 1
                    print(
                        f"  [DYN-PREV {dia}] {spec.fonte_id:26s} | {time.perf_counter()-t0:5.1f}s | "
                        f"runs={r.get('rodadas')} | {r.get('tamanho_bytes', 0)/1e6:5.2f} MB",
                        flush=True,
                    )
            relatorio["dynamical_previsoes"] = cont_dp

    # 9. Raios reais observados pelo satélite NOAA GOES-19 GLM (Brasil inteiro)
    if "goes19_glm" in fontes:
        dias_glm = list(enumerate(iterar_dias(inicio, fim), 1))[
            particao_indice::total_particoes
        ]
        total_g = len(iterar_dias(inicio, fim))
        sem_g = asyncio.Semaphore(workers_wn3)

        async def _worker_glm(idx: int, dia_alvo: date) -> str:
            async with sem_g:
                t0 = time.perf_counter()
                r = await coletar_dia_goes19_glm(
                    dia=dia_alvo,
                    horas_utc=horas_glm,
                    dir_saida=dir_obs / "goes19_glm",
                    url_base_s3=url_goes19_s3,
                    endereco_local=endereco_local,
                )
                if r["status"] == "ok":
                    print(
                        f"  [GLM {idx:3d}/{total_g}] {dia_alvo} | {time.perf_counter()-t0:5.1f}s | "
                        f"flashes={r.get('total_flashes')} | {r.get('tamanho_bytes', 0)/1e6:.2f} MB",
                        flush=True,
                    )
                return str(r["status"])

        resultados_g = await asyncio.gather(
            *(_worker_glm(idx, dia_alvo) for idx, dia_alvo in dias_glm)
        )
        relatorio["goes19_glm"] = {"dias_baixados": sum(1 for st in resultados_g if st == "ok")}

    # 10. Chuva horária CPTEC/INPE MERGE (0,10°, satélite GPM + pluviômetros, Brasil inteiro)
    if "inpe_merge" in fontes:
        dias_mg = list(enumerate(iterar_dias(inicio, fim), 1))[
            particao_indice::total_particoes
        ]
        total_mg = len(iterar_dias(inicio, fim))
        sem_mg = asyncio.Semaphore(workers_pardig)

        async def _worker_merge(idx: int, dia_alvo: date) -> str:
            async with sem_mg:
                t0 = time.perf_counter()
                r = await coletar_dia_inpe_merge(
                    dia=dia_alvo,
                    horas_utc=horas_inpe_merge,
                    dir_saida=dir_obs / "inpe_merge",
                    url_base=url_inpe_merge,
                    endereco_local=endereco_local,
                )
                if r["status"] == "ok":
                    print(
                        f"  [MERGE {idx:3d}/{total_mg}] {dia_alvo} | {time.perf_counter()-t0:5.1f}s | "
                        f"h={r.get('horas_ok')}/24 | pos={r.get('linhas_positivas')} | "
                        f"{r.get('tamanho_bytes', 0)/1e6:.2f} MB",
                        flush=True,
                    )
                return str(r["status"])

        resultados_mg = await asyncio.gather(
            *(_worker_merge(idx, dia_alvo) for idx, dia_alvo in dias_mg)
        )
        relatorio["inpe_merge"] = {"dias_baixados": sum(1 for st in resultados_mg if st == "ok")}

    return relatorio
