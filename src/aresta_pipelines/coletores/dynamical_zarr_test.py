# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor Dynamical.org (Icechunk/Zarr v3) com stores Zarr reais em disco."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import zarr

from aresta_pipelines.coletores.dynamical_zarr import (
    coletar_dia_previsao_dynamical,
    coletar_mes_observacao_dynamical,
)
from aresta_pipelines.configuracao import DefinicaoFonteDynamical


def _criar_zarr_previsao_real(
    caminho: Path,
    ordem_gefs: bool,
    eh_ensemble: bool,
    unidade_tempo: str = "seconds since 1970-01-01",
) -> zarr.Group:
    grp = zarr.open_group(caminho, mode="w")
    t_init = int(datetime(2026, 9, 10, 0, 0, tzinfo=UTC).timestamp())
    if "nanosecond" in unidade_tempo:
        init_vals = np.array([t_init * 1_000_000_000], dtype=np.int64)
        lead_vals = np.array([0, 3 * 3600 * 1_000_000_000, 6 * 3600 * 1_000_000_000], dtype=np.int64)
    else:
        init_vals = np.array([t_init], dtype=np.int64)
        lead_vals = np.array([0, 3 * 3600, 6 * 3600], dtype=np.int64)

    a_init = grp.create_array("init_time", data=init_vals, dimension_names=("init_time",))
    a_init.attrs["units"] = unidade_tempo
    a_lead = grp.create_array("lead_time", data=lead_vals, dimension_names=("lead_time",))
    a_lead.attrs["units"] = unidade_tempo

    # Latitude decrescente (padrão Dynamical 90..-90) ou crescente para testar ambos os caminhos
    lats = np.array([-19.5, -20.0, -20.5], dtype=np.float64) if not ordem_gefs else np.array([-20.5, -20.0, -19.5], dtype=np.float64)
    lons = np.array([-44.5, -44.0, -43.5], dtype=np.float64)
    grp.create_array("latitude", data=lats, dimension_names=("latitude",))
    grp.create_array("longitude", data=lons, dimension_names=("longitude",))

    if eh_ensemble:
        # 4 membros com taxas distintas no passo +3h (dt = 10800s): 0, 0.5/10800, 5.0/10800, 12.0/10800 mm/s
        # -> mm = [0.0, 0.5, 5.0, 12.0] => P(>=0.2)=0.75, P(>=2)=0.50, P(>=10)=0.25; lead 0 = NaN
        prec_t_m = np.full((1, 3, 4, 3, 3), np.nan, dtype=np.float32)
        for m, mm_val in enumerate([-0.01, 0.5, 5.0, 12.0]):
            prec_t_m[0, 1, m, :, :] = mm_val / 10800.0
            prec_t_m[0, 2, m, :, :] = 0.0
        temp_t_m = np.full((1, 3, 4, 3, 3), 24.0, dtype=np.float32)
        dp_t_m = np.full((1, 3, 4, 3, 3), 16.0, dtype=np.float32)
        rh_t_m = np.full((1, 3, 4, 3, 3), 65.0, dtype=np.float32)
        u_t_m = np.full((1, 3, 4, 3, 3), 0.0, dtype=np.float32)
        v_t_m = np.full((1, 3, 4, 3, 3), -5.0, dtype=np.float32)  # 18 km/h de Norte (0° / 360°)
        gust_t_m = np.full((1, 3, 4, 3, 3), 10.0, dtype=np.float32)  # 36 km/h
        cld_t_m = np.full((1, 3, 4, 3, 3), 50.0, dtype=np.float32)
        rad_t_m = np.full((1, 3, 4, 3, 3), 400.0, dtype=np.float32)
        msl_t_m = np.full((1, 3, 4, 3, 3), 101_200.0, dtype=np.float32)

        dims = (
            ("init_time", "ensemble_member", "lead_time", "latitude", "longitude")
            if ordem_gefs
            else ("init_time", "lead_time", "ensemble_member", "latitude", "longitude")
        )
        def _arr(x: np.ndarray) -> np.ndarray:
            return np.transpose(x, (0, 2, 1, 3, 4)) if ordem_gefs else x

        grp.create_array("precipitation_surface", data=_arr(prec_t_m), dimension_names=dims)
        grp.create_array("temperature_2m", data=_arr(temp_t_m), dimension_names=dims)
        grp.create_array("dew_point_temperature_2m", data=_arr(dp_t_m), dimension_names=dims)
        grp.create_array("relative_humidity_2m", data=_arr(rh_t_m), dimension_names=dims)
        grp.create_array("wind_u_10m", data=_arr(u_t_m), dimension_names=dims)
        grp.create_array("wind_v_10m", data=_arr(v_t_m), dimension_names=dims)
        grp.create_array("wind_gust_10m", data=_arr(gust_t_m), dimension_names=dims)
        grp.create_array("total_cloud_cover_atmosphere", data=_arr(cld_t_m), dimension_names=dims)
        grp.create_array("downward_short_wave_radiation_flux_surface", data=_arr(rad_t_m), dimension_names=dims)
        grp.create_array("pressure_reduced_to_mean_sea_level", data=_arr(msl_t_m), dimension_names=dims)
    else:
        dims = ("init_time", "lead_time", "latitude", "longitude")
        prec = np.zeros((1, 3, 3, 3), dtype=np.float32)
        prec[0, 1, :, :] = 3.0 / 10800.0
        grp.create_array("precipitation_surface", data=prec, dimension_names=dims)
        grp.create_array("temperature_2m", data=np.full((1, 3, 3, 3), 22.5, dtype=np.float32), dimension_names=dims)
        grp.create_array("dew_point_temperature_2m", data=np.full((1, 3, 3, 3), 14.0, dtype=np.float32), dimension_names=dims)
        grp.create_array("relative_humidity_2m", data=np.full((1, 3, 3, 3), 60.0, dtype=np.float32), dimension_names=dims)
        grp.create_array("wind_u_10m", data=np.full((1, 3, 3, 3), 3.0, dtype=np.float32), dimension_names=dims)
        grp.create_array("wind_v_10m", data=np.full((1, 3, 3, 3), 4.0, dtype=np.float32), dimension_names=dims)
        grp.create_array("total_cloud_cover_atmosphere", data=np.full((1, 3, 3, 3), 25.0, dtype=np.float32), dimension_names=dims)
        grp.create_array("downward_short_wave_radiation_flux_surface", data=np.full((1, 3, 3, 3), 500.0, dtype=np.float32), dimension_names=dims)
        grp.create_array("pressure_reduced_to_mean_sea_level", data=np.full((1, 3, 3, 3), 101_500.0, dtype=np.float32), dimension_names=dims)
    return grp


def test_coletar_dia_previsao_dynamical_ensemble_e_deterministico_com_zarr_real(tmp_path: Path):
    cel_arq = tmp_path / "cel.parquet"
    pl.DataFrame(
        {"celula_id": ["y1_x1"], "idx_y": [1], "idx_x": [1], "lat_celula": [-20.0], "lon_celula": [-44.0]}
    ).write_parquet(cel_arq)

    todas_vars = (
        "precipitation_surface",
        "temperature_2m",
        "dew_point_temperature_2m",
        "relative_humidity_2m",
        "wind_u_10m",
        "wind_v_10m",
        "wind_gust_10m",
        "total_cloud_cover_atmosphere",
        "downward_short_wave_radiation_flux_surface",
        "pressure_reduced_to_mean_sea_level",
    )

    # 1. Ensemble ordem IFS (init, lead, member, lat, lon) com nanossegundos
    grp_ifs = _criar_zarr_previsao_real(tmp_path / "ifs.zarr", ordem_gefs=False, eh_ensemble=True, unidade_tempo="nanoseconds since 1970-01-01")
    spec_ifs = DefinicaoFonteDynamical("ifs_teste", "ensemble", "local://ifs", todas_vars, date(2026, 9, 1), date(2026, 9, 30))
    res1 = coletar_dia_previsao_dynamical(
        "ifs_teste",
        date(2026, 9, 10),
        caminho_celulas=cel_arq,
        dir_saida=tmp_path / "out_ifs",
        abridor_zarr=lambda _: grp_ifs,
        especificacao_override=spec_ifs,
    )
    assert res1["status"] == "ok"
    assert res1["rodadas"] == 1
    df = pl.read_parquet(tmp_path / "out_ifs" / "ano=2026" / "mes=09" / "dia=10" / "dados.parquet")
    row_3h = df.filter(pl.col("lead_hours") == 3)
    assert abs(row_3h["prob_chuva_0p2mm"][0] - 0.75) < 1e-4
    assert abs(row_3h["prob_chuva_2mm"][0] - 0.50) < 1e-4
    assert abs(row_3h["prob_chuva_10mm"][0] - 0.25) < 1e-4
    assert abs(row_3h["vento_kmh"][0] - 18.0) < 1e-3
    assert abs(row_3h["rajada_kmh"][0] - 36.0) < 1e-3
    assert abs(row_3h["pressao_nivel_mar_hpa"][0] - 1012.0) < 1e-2

    # Idempotência e dia sem rodadas
    res_dup = coletar_dia_previsao_dynamical(
        "ifs_teste", date(2026, 9, 10), caminho_celulas=cel_arq, dir_saida=tmp_path / "out_ifs", especificacao_override=spec_ifs
    )
    assert res_dup["status"] == "ja_existente"
    res_vazio = coletar_dia_previsao_dynamical(
        "ifs_teste", date(2026, 9, 11), caminho_celulas=cel_arq, dir_saida=tmp_path / "out_ifs", grupo=grp_ifs, especificacao_override=spec_ifs
    )
    assert res_vazio["status"] == "sem_rodadas"

    # 2. Ensemble ordem GEFS (init, member, lead, lat, lon) e lat crescente
    grp_gefs = _criar_zarr_previsao_real(tmp_path / "gefs.zarr", ordem_gefs=True, eh_ensemble=True)
    res_g = coletar_dia_previsao_dynamical(
        "ifs_teste", date(2026, 9, 10), caminho_celulas=cel_arq, dir_saida=tmp_path / "out_gefs", grupo=grp_gefs, especificacao_override=spec_ifs
    )
    assert res_g["status"] == "ok"

    # 3. Determinístico (GFS / AIFS Single)
    grp_det = _criar_zarr_previsao_real(tmp_path / "det.zarr", ordem_gefs=False, eh_ensemble=False)
    spec_det = DefinicaoFonteDynamical("det_teste", "deterministico", "local://det", todas_vars, date(2026, 9, 1), date(2026, 9, 30))
    res_d = coletar_dia_previsao_dynamical(
        "det_teste", date(2026, 9, 10), caminho_celulas=cel_arq, dir_saida=tmp_path / "out_det", grupo=grp_det, especificacao_override=spec_det
    )
    assert res_d["status"] == "ok"
    df_d = pl.read_parquet(tmp_path / "out_det" / "ano=2026" / "mes=09" / "dia=10" / "dados.parquet")
    row_d3 = df_d.filter(pl.col("lead_hours") == 3)
    assert abs(row_d3["chuva_mm"][0] - 3.0) < 1e-3
    assert abs(row_d3["vento_kmh"][0] - 18.0) < 1e-3
    assert abs(row_d3["pressao_nivel_mar_hpa"][0] - 1015.0) < 1e-2


def test_coletar_mes_observacao_dynamical_extrai_imerg_com_qualidade_e_chirps_seco(tmp_path: Path):
    # 1. IMERG com qualidade e unidade em segundos
    grp_im = zarr.open_group(tmp_path / "imerg.zarr", mode="w")
    t0 = int(datetime(2026, 9, 5, 0, 0, tzinfo=UTC).timestamp())
    a_t = grp_im.create_array("time", data=np.array([t0, t0 + 1800], dtype=np.int64), dimension_names=("time",))
    a_t.attrs["units"] = "seconds since 1970-01-01"
    grp_im.create_array("latitude", data=np.array([-19.95, -20.05], dtype=np.float64), dimension_names=("latitude",))
    grp_im.create_array("longitude", data=np.array([-43.95, -43.85], dtype=np.float64), dimension_names=("longitude",))
    prec = np.zeros((2, 2, 2), dtype=np.float32)
    prec[0, 0, 1] = 3.6 / 1800.0  # 3.6 mm em 30 min
    grp_im.create_array("precipitation_surface", data=prec, dimension_names=("time", "latitude", "longitude"))
    grp_im.create_array("precipitation_quality_index_surface", data=np.full((2, 2, 2), 0.9, dtype=np.float32), dimension_names=("time", "latitude", "longitude"))

    spec_im = DefinicaoFonteDynamical("imerg_t", "observacao", "local://im", ("precipitation_surface", "precipitation_quality_index_surface"), date(2026, 9, 1), date(2026, 9, 30), passo_padrao_segundos=1800)
    r_im = coletar_mes_observacao_dynamical(
        "imerg_t", 2026, 9, dir_saida=tmp_path / "out_im", abridor_zarr=lambda _: grp_im, especificacao_override=spec_im
    )
    assert r_im["status"] == "ok"
    assert r_im["linhas_positivas"] == 1
    df_im = pl.read_parquet(tmp_path / "out_im" / "ano=2026" / "mes=09" / "dados.parquet")
    assert abs(df_im["chuva_mm"][0] - 3.6) < 1e-3
    assert abs(df_im["qualidade_imerg"][0] - 0.9) < 1e-3

    # Idempotência e mês sem dados
    assert coletar_mes_observacao_dynamical("imerg_t", 2026, 9, dir_saida=tmp_path / "out_im", especificacao_override=spec_im)["status"] == "ja_existente"
    assert coletar_mes_observacao_dynamical("imerg_t", 2026, 10, dir_saida=tmp_path / "out_im", grupo=grp_im, especificacao_override=spec_im)["status"] == "sem_dados"

    # 2. CHIRPS em unidade 'days since 1970-01-01', 100% seco (sem chuva positiva) e com qualidade ausente
    grp_ch = zarr.open_group(tmp_path / "chirps.zarr", mode="w")
    dia_idx = (date(2026, 9, 1) - date(1970, 1, 1)).days
    a_tc = grp_ch.create_array("time", data=np.array([dia_idx], dtype=np.int64), dimension_names=("time",))
    a_tc.attrs["units"] = "days since 1970-01-01"
    grp_ch.create_array("latitude", data=np.array([-20.0], dtype=np.float64), dimension_names=("latitude",))
    grp_ch.create_array("longitude", data=np.array([-44.0], dtype=np.float64), dimension_names=("longitude",))
    grp_ch.create_array("precipitation_surface", data=np.zeros((1, 1, 1), dtype=np.float32), dimension_names=("time", "latitude", "longitude"))
    grp_ch.create_array("precipitation_quality_index_surface", data=np.ones((1, 1, 1), dtype=np.float32), dimension_names=("time", "latitude", "longitude"))

    spec_ch = DefinicaoFonteDynamical("chirps_t", "observacao", "local://ch", ("precipitation_surface",), date(2026, 9, 1), date(2026, 9, 30), passo_padrao_segundos=86400)
    r_ch = coletar_mes_observacao_dynamical(
        "chirps_t", 2026, 9, dir_saida=tmp_path / "out_ch", grupo=grp_ch, especificacao_override=spec_ch
    )
    assert r_ch["status"] == "ok"
    assert r_ch["linhas_positivas"] == 0
