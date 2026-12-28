# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor CPTEC/INPE MERGE horário com GRIB2 real (`gribberish`)."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.coletores.inpe_merge import (
    coletar_dia_inpe_merge,
    extrair_chuva_brasil_grib2,
)
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_grib2_inpe_merge_bytes,
)


def test_extrair_chuva_brasil_grib2_recorta_bbox_converte_lon180_e_valida_variavel():
    # Grade 2x3: col 0 fora do Brasil (-74.15°), cols 1..2 dentro (-73.95°, -73.85°)
    # Linha 0 dentro (-20.05°), linha 1 dentro (-19.95°)
    grade = np.array([[5.0, 0.0, 12.25], [8.0, 1.5, 0.0]], dtype=np.float64)
    raw = gerar_grib2_inpe_merge_bytes(grade, lat_ini=-20.05, lon_ini_360=285.95, passo=0.1)
    # lon_ini_360 = 285.95 -> -74.05 (fora), 286.05 -> -73.95 (dentro), 286.15 -> -73.85 (dentro)
    lats, lons, mm = extrair_chuva_brasil_grib2(raw)
    assert len(mm) == 2
    # Esperados: (-20.05, -73.85, 12.25) e (-19.95, -73.95, 1.5)
    assert abs(float(lats[0]) - (-20.05)) < 1e-3
    assert abs(float(lons[0]) - (-73.85)) < 1e-3
    assert abs(float(mm[0]) - 12.25) < 1e-2
    assert abs(float(lats[1]) - (-19.95)) < 1e-3
    assert abs(float(lons[1]) - (-73.95)) < 1e-3
    assert abs(float(mm[1]) - 1.50) < 1e-2

    # Grade sem chuva positiva no Brasil retorna arrays vazios
    raw_seco = gerar_grib2_inpe_merge_bytes(np.zeros((2, 2), dtype=np.float64))
    lats_z, lons_z, mm_z = extrair_chuva_brasil_grib2(raw_seco)
    assert len(lats_z) == len(lons_z) == len(mm_z) == 0

    # Grade totalmente fora do Brasil retorna arrays vazios
    raw_fora = gerar_grib2_inpe_merge_bytes(
        np.full((2, 2), 9.0, dtype=np.float64), lat_ini=-50.05, lon_ini_360=280.05
    )
    assert len(extrair_chuva_brasil_grib2(raw_fora)[2]) == 0

    # Fail-Fast: variável GRIB2 diferente de PREC (ex.: PRMSL = cat 3, param 1) lança ValueError
    raw_prmsl = gerar_grib2_inpe_merge_bytes(
        np.ones((2, 2), dtype=np.float64), param_cat=3, param_num=1
    )
    with pytest.raises(ValueError, match="PREC"):
        extrair_chuva_brasil_grib2(raw_prmsl)


def test_coletar_dia_inpe_merge_baixa_24h_trata_404_dia_seco_e_retomada(tmp_path: Path):
    srv = ServidorHttpFake()
    dia = date(2026, 12, 20)
    # Hora 00: chuva real; hora 01: 404 (ausente); hora 02: hora seca (chuva 0)
    srv.registrar(
        "/2026/12/20/MERGE_CPTEC_2026122000.grib2",
        gerar_grib2_inpe_merge_bytes(
            np.array([[0.0, 4.5], [2.25, 0.0]], dtype=np.float64),
            lat_ini=-19.95,
            lon_ini_360=316.05,
            hora=0,
        ),
    )
    srv.registrar(
        "/2026/12/20/MERGE_CPTEC_2026122002.grib2",
        gerar_grib2_inpe_merge_bytes(
            np.zeros((2, 2), dtype=np.float64),
            lat_ini=-19.95,
            lon_ini_360=316.05,
            hora=2,
        ),
    )
    # Dia seco completo (somente hora 00 presente com 0 mm)
    srv.registrar(
        "/2026/12/21/MERGE_CPTEC_2026122100.grib2",
        gerar_grib2_inpe_merge_bytes(np.zeros((2, 2), dtype=np.float64), dia=21, hora=0),
    )

    with srv:
        res_ok = asyncio.run(
            coletar_dia_inpe_merge(
                dia=dia,
                horas_utc=(0, 1, 2),
                dir_saida=tmp_path / "merge",
                url_base=srv.url_base,
                atraso_retry_s=0.01,
            )
        )
        res_dup = asyncio.run(
            coletar_dia_inpe_merge(
                dia=dia,
                horas_utc=(0, 1, 2),
                dir_saida=tmp_path / "merge",
                url_base=srv.url_base,
            )
        )
        res_seco = asyncio.run(
            coletar_dia_inpe_merge(
                dia=date(2026, 12, 21),
                horas_utc=(0,),
                dir_saida=tmp_path / "merge",
                url_base=srv.url_base,
            )
        )
        res_vazio = asyncio.run(
            coletar_dia_inpe_merge(
                dia=date(2026, 12, 22),
                horas_utc=(0, 1),
                dir_saida=tmp_path / "merge",
                url_base=srv.url_base,
            )
        )

    assert res_ok["status"] == "ok"
    assert res_ok["horas_ok"] == 2
    assert res_ok["linhas_positivas"] == 2
    assert res_dup["status"] == "ja_existente"
    assert res_seco["status"] == "ok"
    assert res_seco["linhas_positivas"] == 0
    assert res_vazio["status"] == "sem_arquivos"

    pasta = tmp_path / "merge" / "ano=2026" / "mes=12" / "dia=20"
    df_dados = pl.read_parquet(pasta / "dados.parquet")
    df_quadros = pl.read_parquet(pasta / "quadros.parquet")
    assert df_dados.height == 2
    assert df_quadros["status"].to_list() == ["ok", "ausente_404", "ok"]
    assert abs(float(df_quadros["chuva_max_mm"][0]) - 4.5) < 1e-2
    assert float(df_quadros["chuva_max_mm"][2]) == 0.0
