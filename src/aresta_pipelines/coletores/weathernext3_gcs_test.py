# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor direto WeatherNext 3 via GCS Zarr v3 (`sharding_indexed`)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import zstandard as zstd

from aresta_pipelines.coletores.weathernext3_gcs import (
    INNER_X,
    INNER_Y,
    NX_INNER,
    SHARD_T,
    SHARD_X,
    SHARD_Y,
    coalescer_ranges,
    coletar_dia_weathernext3_gcs_async,
    horizonte_alvo_rodada,
    indice_init_para_utc,
)
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_shard_weathernext_zarr,
)


def test_coalescer_ranges_e_horizontes_por_rodada():
    assert coalescer_ranges([]) == []
    grupos = coalescer_ranges([(0, 0, 100), (1, 150, 100), (2, 10_000, 100)], gap_max_bytes=100)
    assert len(grupos) == 2
    assert (grupos[0][0], grupos[0][1]) == (0, 250)
    assert horizonte_alvo_rodada(0) == 168
    assert horizonte_alvo_rodada(6) == 168
    assert horizonte_alvo_rodada(1) == 48


def test_coletar_dia_weathernext3_gcs_le_principais_e_horarias_converte_unidades_e_calcula_vento(tmp_path: Path):
    srv = ServidorHttpFake()
    dia = date(2026, 12, 20)
    idx_00 = indice_init_para_utc(datetime(2026, 12, 20, 0, 0, tzinfo=UTC))
    idx_01 = idx_00 + 1
    total_slots = idx_01 + 5

    proc = np.zeros(total_slots, dtype=bool)
    ml = np.zeros(total_slots, dtype="<i8")
    proc[idx_00] = True
    ml[idx_00] = 360
    proc[idx_01] = True
    ml[idx_01] = 48

    srv.registrar("/stats/is_processed/c/0", zstd.ZstdCompressor().compress(proc.tobytes()))
    srv.registrar("/stats/max_lead_hours/c/0", zstd.ZstdCompressor().compress(ml.tobytes()))

    # Célula dentro do shard (1, 8): y=700, x=3160 -> sy=1, sx=8, iy=6, ix=6
    y_c, x_c = 700, 3160
    sy, sx = y_c // SHARD_Y, x_c // SHARD_X
    ic_idx = ((y_c % SHARD_Y) // INNER_Y) * NX_INNER + ((x_c % SHARD_X) // INNER_X)

    def _criar_shard_valor(valor: float) -> bytes:
        bloco = np.full((SHARD_T, INNER_Y, INNER_X), valor, dtype=np.float32)
        return gerar_shard_weathernext_zarr({ic_idx: bloco})

    vars_teste = (
        "temperature_2m_mean",
        "total_precipitation_1hr_mean",
        "wind_speed_10m_mean",
        "u_component_of_wind_10m_mean",
        "v_component_of_wind_10m_mean",
        "total_cloud_cover_mean",
        "surface_solar_radiation_downwards_1hr_mean",
        "mean_sea_level_pressure_mean",
    )
    valores_var = {
        "temperature_2m_mean": 298.15,  # -> 25.0 C
        "total_precipitation_1hr_mean": 0.002,  # -> 2.0 mm
        "wind_speed_10m_mean": 10.0,  # -> 36.0 km/h
        "u_component_of_wind_10m_mean": 0.0,
        "v_component_of_wind_10m_mean": -5.0,  # vento de sul -> 0° / 360°
        "total_cloud_cover_mean": 0.5,  # -> 50.0%
        "surface_solar_radiation_downwards_1hr_mean": 1_800_000.0,  # -> 500.0 W/m2
        "mean_sea_level_pressure_mean": 101_300.0,  # -> 1013.0 hPa
    }

    for idx_run in (idx_00, idx_01):
        for var in vars_teste:
            rota = f"/stats/{var}/c/{idx_run}/0/{sy}/{sx}"
            srv.registrar(rota, _criar_shard_valor(valores_var[var]))
    # Testa retry 503 no primeiro shard e shard sem inner chunk (vazio) no t_bloco 1 da 00Z
    srv.programar_falhas(f"/stats/temperature_2m_mean/c/{idx_00}/0/{sy}/{sx}", [503])
    srv.registrar(
        f"/stats/temperature_2m_mean/c/{idx_00}/1/{sy}/{sx}",
        gerar_shard_weathernext_zarr({}),  # inner chunk ausente (MISSING_SENTINEL)
    )

    # Metadado de publicação BQ_picked_grid_0p1deg para 00Z; 01Z sem marcador (retorna None)
    obj_00 = "weathernext_3_0_0_statistics/zarr/2026_to_present/20261220_00hr_01_preds/BQ_picked_grid_0p1deg"
    srv.registrar(
        f"/spatial/{obj_00}",
        json.dumps({"timeCreated": "2026-12-20T07:30:00Z"}).encode(),
        content_type="application/json",
    )

    cel_path = tmp_path / "cel_wn3.parquet"
    pl.DataFrame({"celula_id": ["g0.1:-20.000,-44.000"], "idx_y": [y_c], "idx_x": [x_c]}).write_parquet(cel_path)

    with srv:
        res = asyncio.run(
            coletar_dia_weathernext3_gcs_async(
                dia=dia,
                horas_utc=(0, 1, 2),  # 00Z (60h via principal=60), 01Z (12h via intermed=12), 02Z (nao proc)
                horizonte_principal_h=60,
                horizonte_intermediario_h=12,
                variaveis=vars_teste,
                caminho_celulas=cel_path,
                dir_saida=tmp_path / "out",
                url_stats_base=f"{srv.url_base}/stats",
                url_spatial_meta=f"{srv.url_base}/spatial",
                provedor_token=lambda: "token-teste",
                atraso_retry_s=0.0,
            )
        )
        res_dup = asyncio.run(
            coletar_dia_weathernext3_gcs_async(
                dia=dia,
                horas_utc=(0,),
                variaveis=vars_teste,
                caminho_celulas=cel_path,
                dir_saida=tmp_path / "out",
                url_stats_base=f"{srv.url_base}/stats",
                url_spatial_meta=f"{srv.url_base}/spatial",
                provedor_token=lambda: "token-teste",
                atraso_retry_s=0.0,
            )
        )
        # Dia fora do vetor proc_arr -> sem_rodadas
        res_vazio = asyncio.run(
            coletar_dia_weathernext3_gcs_async(
                dia=date(2035, 1, 1),
                horas_utc=(0,),
                variaveis=vars_teste,
                caminho_celulas=cel_path,
                dir_saida=tmp_path / "out_vazio",
                url_stats_base=f"{srv.url_base}/stats",
                url_spatial_meta=f"{srv.url_base}/spatial",
                provedor_token=lambda: "token-teste",
                atraso_retry_s=0.0,
            )
        )

    assert res["status"] == "ok"
    assert res["rodadas"] == 2
    assert res["latencias_h"] == [7.5, None]
    assert res["total_linhas"] == 60 + 12
    assert res_dup["status"] == "ja_existente"
    assert res_vazio["status"] == "sem_rodadas"

    df = pl.read_parquet(tmp_path / "out" / "ano=2026" / "mes=12" / "dia=20" / "dados.parquet")
    linha0 = df.row(0, named=True)
    assert abs(linha0["temp_c"] - 25.0) < 1e-3
    assert abs(linha0["chuva_mm"] - 2.0) < 1e-3
    assert abs(linha0["vento_kmh"] - 36.0) < 1e-3
    assert abs(linha0["cobertura_nuvens_pct"] - 50.0) < 1e-3
    assert abs(linha0["radiacao_solar_wm2"] - 500.0) < 1e-2
    assert abs(linha0["pressao_nivel_mar_hpa"] - 1013.0) < 1e-2
    assert abs(linha0["vento_dir_graus"] - 0.0) < 1e-2
