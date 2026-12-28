# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor NOAA GOES-19 GLM com arquivos NetCDF4/HDF5 reais."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from aresta_pipelines.coletores.goes19_glm import (
    coletar_dia_goes19_glm,
    extrair_flashes_brasil_netcdf,
)
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_netcdf_glm_bytes,
    gerar_xml_list_keys_s3,
)


def test_extrair_flashes_brasil_netcdf_filtra_qualidade_bbox_e_desempacota_unsigned():
    prod_s = float(
        int(datetime(2026, 9, 1, 0, 0, tzinfo=UTC).timestamp())
        - int(datetime(2000, 1, 1, 12, 0, tzinfo=UTC).timestamp())
    )
    # 1) Válido em MG com offset_u16 > 32767 (prova desempacotamento unsigned int16!)
    # 2) Fora do Brasil (EUA) -> filtrado
    # 3) Qualidade ruim (flag=1) -> filtrado
    nc = gerar_netcdf_glm_bytes(
        prod_s,
        [
            (-19.92, -43.94, 40_000, 250, 120, 0),
            (30.0, -95.0, 10_000, 100, 50, 0),
            (-22.9, -43.2, 10_000, 100, 50, 1),
        ],
    )
    res = extrair_flashes_brasil_netcdf(nc)
    assert res is not None
    ts_us, lats, lons, energias, areas = res
    assert len(ts_us) == 1
    assert abs(lats[0] - (-19.92)) < 1e-4
    assert abs(lons[0] - (-43.94)) < 1e-4
    # offset 40000 * 0.001 - 5.0 = +35.0s após 2026-09-01T00:00:00Z
    esperado_us = int(datetime(2026, 9, 1, 0, 0, 35, tzinfo=UTC).timestamp() * 1_000_000)
    assert abs(int(ts_us[0]) - esperado_us) < 1_000
    assert abs(energias[0] - 250.0) < 1e-3
    assert abs(areas[0] - 12.0) < 1e-3

    # NetCDF sem flashes, só fora do Brasil ou com offset fill_value (65535 -> NaN) retornam None
    assert extrair_flashes_brasil_netcdf(gerar_netcdf_glm_bytes(prod_s, [])) is None
    assert extrair_flashes_brasil_netcdf(gerar_netcdf_glm_bytes(prod_s, [(40.0, -100.0, 6000, 10, 10, 0)])) is None
    assert extrair_flashes_brasil_netcdf(gerar_netcdf_glm_bytes(prod_s, [(-19.9, -43.9, 65535, 10, 10, 0)])) is None


def test_coletar_dia_goes19_glm_baixa_agrega_grade_e_trata_404_e_dia_seco(tmp_path: Path):
    srv = ServidorHttpFake()
    dia = date(2026, 9, 1)  # doy 244
    prod_s = float(
        int(datetime(2026, 9, 1, 0, 0, tzinfo=UTC).timestamp())
        - int(datetime(2000, 1, 1, 12, 0, tzinfo=UTC).timestamp())
    )
    chave_ok = "GLM-L2-LCFA/2026/244/00/OR_GLM-L2-LCFA_G19_s20262440000000.nc"
    chave_404 = "GLM-L2-LCFA/2026/244/00/OR_GLM-L2-LCFA_G19_s20262440000200.nc"
    srv.registrar(
        "/?list-type=2&prefix=GLM-L2-LCFA/2026/244/00/&max-keys=1000",
        gerar_xml_list_keys_s3([chave_ok, chave_404]),
    )
    srv.registrar(
        f"/{chave_ok}",
        gerar_netcdf_glm_bytes(
            prod_s,
            [
                (-19.91, -43.91, 6000, 100, 20, 0),
                (-19.92, -43.92, 7000, 150, 30, 0),
            ],
        ),
    )

    # Dia sem nenhum arquivo listado no S3
    srv.registrar(
        "/?list-type=2&prefix=GLM-L2-LCFA/2026/245/00/&max-keys=1000",
        gerar_xml_list_keys_s3([]),
    )
    # Dia com arquivo presente mas sem raios no Brasil (dia seco)
    chave_seco = "GLM-L2-LCFA/2026/246/00/OR_GLM-L2-LCFA_G19_seco.nc"
    srv.registrar(
        "/?list-type=2&prefix=GLM-L2-LCFA/2026/246/00/&max-keys=1000",
        gerar_xml_list_keys_s3([chave_seco]),
    )
    srv.registrar(f"/{chave_seco}", gerar_netcdf_glm_bytes(prod_s, []))

    with srv:
        res1 = asyncio.run(
            coletar_dia_goes19_glm(
                dia=dia,
                horas_utc=(0,),
                dir_saida=tmp_path / "glm",
                url_base_s3=srv.url_base,
                atraso_retry_s=0.01,
            )
        )
        res_dup = asyncio.run(
            coletar_dia_goes19_glm(
                dia=dia,
                horas_utc=(0,),
                dir_saida=tmp_path / "glm",
                url_base_s3=srv.url_base,
            )
        )
        res_vazio = asyncio.run(
            coletar_dia_goes19_glm(
                dia=date(2026, 9, 2),
                horas_utc=(0,),
                dir_saida=tmp_path / "glm",
                url_base_s3=srv.url_base,
            )
        )
        res_seco = asyncio.run(
            coletar_dia_goes19_glm(
                dia=date(2026, 9, 3),
                horas_utc=(0,),
                dir_saida=tmp_path / "glm",
                url_base_s3=srv.url_base,
            )
        )

    assert res1["status"] == "ok"
    assert res1["total_flashes"] == 2
    assert res1["celulas_hora"] == 1
    assert res_dup["status"] == "ja_existente"
    assert res_vazio["status"] == "sem_arquivos"
    assert res_seco["status"] == "ok"
    assert res_seco["total_flashes"] == 0

    df_grade = pl.read_parquet(tmp_path / "glm" / "ano=2026" / "mes=09" / "dia=01" / "grade_horaria.parquet")
    assert df_grade["total_flashes"][0] == 2
    assert abs(df_grade["energia_total_fj"][0] - 250.0) < 1e-3
