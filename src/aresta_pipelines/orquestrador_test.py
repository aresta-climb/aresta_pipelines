# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes de integração ponta a ponta do orquestrador (piloto e download retomável)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import zarr
import zstandard as zstd

from aresta_pipelines.coletores.weathernext3_gcs import (
    INNER_X,
    INNER_Y,
    NX_INNER,
    SHARD_T,
    SHARD_X,
    SHARD_Y,
    indice_init_para_utc,
)
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_arquivo_om_bytes,
    gerar_chunk_pardig_zstd,
    gerar_grib2_inpe_merge_bytes,
    gerar_netcdf_glm_bytes,
    gerar_shard_weathernext_zarr,
    gerar_xml_list_bucket_s3,
    gerar_xml_list_keys_s3,
    gerar_zip_inmet_bytes,
)
from aresta_pipelines.orquestrador import (
    executar_download_completo,
    executar_piloto_recorte_a,
    intervalo_efetivo_modelo,
    iterar_dias,
)


def _preparar_ambiente_integracao(tmp_path: Path) -> tuple[ServidorHttpFake, Path]:
    raiz = tmp_path / "dados"
    (raiz / "brutos" / "inmet").mkdir(parents=True)
    dir_cel = raiz / "parquet" / "malha" / "celulas_por_modelo"
    dir_cel.mkdir(parents=True)

    # INMET 2026.zip local
    csv_inmet = "\n".join(
        [
            "REGIAO:;CO", "UF:;DF", "ESTACAO:;BRASILIA", "CODIGO (WMO):;A001",
            "LATITUDE:;-15,79", "LONGITUDE:;-47,93", "ALTITUDE:;1161,0", "DATA DE FUNDACAO:;01/01/00",
            "Data;Hora UTC;PRECIP;P;PMAX;PMIN;RAD;T;TD;TMAX;TMIN;TDMAX;TDMIN;URMAX;URMIN;UR;VDIR;VRAJ;VVEL;",
            "2026/11/20;1200 UTC;0;888,0;888,0;888,0;1000,0;24,0;16,0;25,0;23,0;16,0;15,0;70;60;65;180;4,0;2,0;",
        ]
    )
    (raiz / "brutos" / "inmet" / "2026.zip").write_bytes(gerar_zip_inmet_bytes({"A001.CSV": csv_inmet}))

    # Células mínimas para Open-Meteo (ecmwf_ifs025) e WeatherNext 3
    pl.DataFrame(
        {
            "celula_id": ["y1_x2"],
            "idx_y": [1],
            "idx_x": [2],
            "lat_celula": [-20.0],
            "lon_celula": [-44.0],
        }
    ).write_parquet(dir_cel / "ecmwf_ifs025.parquet")
    pl.DataFrame({"celula_id": ["g0.1:-20.000,-44.000"], "idx_y": [700], "idx_x": [3160]}).write_parquet(
        dir_cel / "weathernext_3.parquet"
    )

    srv = ServidorHttpFake()

    # Open-Meteo ecmwf_ifs025 em 2026-12-20
    srv.registrar(
        "/?list-type=2&prefix=data_run/ecmwf_ifs025/2026/12/20/&delimiter=/",
        gerar_xml_list_bucket_s3(["data_run/ecmwf_ifs025/2026/12/20/1200Z/"]),
    )
    meta_om = {
        "reference_time": "2026-12-20T12:00:00Z",
        "created_at": "2026-12-20T19:00:00Z",
        "valid_times": ["2026-12-20T12:00Z", "2026-12-20T15:00Z"],
    }
    srv.registrar("/data_run/ecmwf_ifs025/2026/12/20/1200Z/meta.json", json.dumps(meta_om).encode())
    arr = np.full((3, 4, 2), 1.5, dtype=np.float32)
    om_bytes = gerar_arquivo_om_bytes(arr, chunks=[1, 4, 2])
    srv.registrar("/data_run/ecmwf_ifs025/2026/12/20/1200Z/precipitation.om", om_bytes)
    srv.registrar("/data_run/ecmwf_ifs025/2026/12/20/1200Z/cape.om", om_bytes)

    # PARDIG-NRT quadro 00:00
    srv.registrar(
        "/pardig/20261220T000000/predictions.zarr/precipitation/c/0/0",
        gerar_chunk_pardig_zstd({(700, 3160): 0.02}),
    )

    # GOES-19 GLM em 2026-12-20 (doy 354) hora 00
    chave_glm = "GLM-L2-LCFA/2026/354/00/OR_GLM-L2-LCFA_G19_s20263540000000.nc"
    srv.registrar(
        "/glm/?list-type=2&prefix=GLM-L2-LCFA/2026/354/00/&max-keys=1000",
        gerar_xml_list_keys_s3([chave_glm]),
    )
    prod_s = float(
        int(datetime(2026, 12, 20, 0, 0, tzinfo=UTC).timestamp())
        - int(datetime(2000, 1, 1, 12, 0, tzinfo=UTC).timestamp())
    )
    srv.registrar(f"/glm/{chave_glm}", gerar_netcdf_glm_bytes(prod_s, [(-19.9, -43.9, 6000, 50, 10, 0)]))

    # CPTEC/INPE MERGE em 2026-12-20 hora 00
    srv.registrar(
        "/merge/2026/12/20/MERGE_CPTEC_2026122000.grib2",
        gerar_grib2_inpe_merge_bytes(
            np.array([[0.0, 3.5]], dtype=np.float64),
            lat_ini=-19.95,
            lon_ini_360=316.05,
            hora=0,
        ),
    )

    # WeatherNext 3 GCS
    idx_00 = indice_init_para_utc(datetime(2026, 12, 20, 0, 0, tzinfo=UTC))
    proc = np.zeros(idx_00 + 2, dtype=bool)
    ml = np.zeros(idx_00 + 2, dtype="<i8")
    proc[idx_00] = True
    ml[idx_00] = 48
    srv.registrar("/wn3/is_processed/c/0", zstd.ZstdCompressor().compress(proc.tobytes()))
    srv.registrar("/wn3/max_lead_hours/c/0", zstd.ZstdCompressor().compress(ml.tobytes()))
    sy, sx = 700 // SHARD_Y, 3160 // SHARD_X
    ic_idx = ((700 % SHARD_Y) // INNER_Y) * NX_INNER + ((3160 % SHARD_X) // INNER_X)
    shard = gerar_shard_weathernext_zarr({ic_idx: np.full((SHARD_T, INNER_Y, INNER_X), 295.15, dtype=np.float32)})
    srv.registrar(f"/wn3/temperature_2m_mean/c/{idx_00}/0/{sy}/{sx}", shard)

    return srv, raiz


def test_iterar_dias_e_intervalo_efetivo_respeitam_janelas_dos_modelos():
    assert iterar_dias(date(2026, 12, 20), date(2026, 12, 21)) == [date(2026, 12, 20), date(2026, 12, 21)]
    d0, d1 = intervalo_efetivo_modelo("dwd_icon", date(2026, 9, 1), date(2026, 12, 27))
    assert (d0, d1) == (date(2026, 9, 25), date(2026, 11, 30))


def test_executar_piloto_e_download_completo_ponta_a_ponta_com_fakes_reais(tmp_path: Path):
    srv, raiz = _preparar_ambiente_integracao(tmp_path)

    with srv:
        res_pil = asyncio.run(
            executar_piloto_recorte_a(
                raiz_dados=raiz,
                dia_piloto=date(2026, 12, 20),
                dia_inmet=date(2026, 11, 20),
                modelos_ids=("ecmwf_ifs025",),
                horas_wn3=(0,),
                variaveis_wn3=("temperature_2m_mean",),
                total_quadros_pardig=1,
                url_base_s3=srv.url_base,
                url_pardig_base=f"{srv.url_base}/pardig",
                url_wn3_stats=f"{srv.url_base}/wn3",
                url_wn3_spatial=f"{srv.url_base}/spatial",
                provedor_token=lambda: "tok",
            )
        )
        assert res_pil["inmet"]["status"] == "ok"
        assert res_pil["pardig_nrt"]["status"] == "ok"
        assert res_pil["weathernext_3"]["status"] == "ok"
        assert res_pil["open_meteo"]["ecmwf_ifs025"]["status"] == "ok"
        assert (raiz / "piloto" / "resumo_piloto.json").exists()

        # Stores Zarr v3 reais em disco para Dynamical.org (observação IMERG + ensemble IFS ENS)
        t_20 = int(datetime(2026, 12, 20, 0, 0, tzinfo=UTC).timestamp())
        grp_obs = zarr.open_group(tmp_path / "dyn_obs.zarr", mode="w")
        a_t = grp_obs.create_array("time", data=np.array([t_20], dtype=np.int64), dimension_names=("time",))
        a_t.attrs["units"] = "seconds since 1970-01-01"
        grp_obs.create_array("latitude", data=np.array([-20.0], dtype=np.float64), dimension_names=("latitude",))
        grp_obs.create_array("longitude", data=np.array([-44.0], dtype=np.float64), dimension_names=("longitude",))
        grp_obs.create_array("precipitation_surface", data=np.full((1, 1, 1), 0.001, dtype=np.float32), dimension_names=("time", "latitude", "longitude"))

        grp_ens = zarr.open_group(tmp_path / "dyn_ens.zarr", mode="w")
        a_i = grp_ens.create_array("init_time", data=np.array([t_20], dtype=np.int64), dimension_names=("init_time",))
        a_i.attrs["units"] = "seconds since 1970-01-01"
        a_l = grp_ens.create_array("lead_time", data=np.array([0, 3 * 3600], dtype=np.int64), dimension_names=("lead_time",))
        a_l.attrs["units"] = "seconds since 1970-01-01"
        grp_ens.create_array("latitude", data=np.array([-20.0], dtype=np.float64), dimension_names=("latitude",))
        grp_ens.create_array("longitude", data=np.array([-44.0], dtype=np.float64), dimension_names=("longitude",))
        grp_ens.create_array(
            "precipitation_surface",
            data=np.full((1, 2, 2, 1, 1), 0.0005, dtype=np.float32),
            dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
        )

        proxies_vistos: list[str | None] = []

        def _abridor_teste(url: str, proxy_url: str | None = None):
            proxies_vistos.append(proxy_url)
            return grp_obs if "imerg" in url else grp_ens

        # Download completo (testa também open_meteo_convectivo, dynamical_obs e dynamical_previsoes)
        res_dl = asyncio.run(
            executar_download_completo(
                modelos_open_meteo=("ecmwf_ifs025", "dwd_icon"),
                inicio=date(2026, 12, 20),
                fim=date(2026, 12, 20),
                raiz_dados=raiz,
                horas_wn3=(0,),
                variaveis_wn3=("temperature_2m_mean",),
                total_quadros_pardig=1,
                url_base_s3=srv.url_base,
                url_pardig_base=f"{srv.url_base}/pardig",
                url_wn3_stats=f"{srv.url_base}/wn3",
                url_wn3_spatial=f"{srv.url_base}/spatial",
                provedor_token=lambda: "tok",
                endereco_local="127.0.0.1",
                fontes_dynamical=("nasa_imerg_late", "ecmwf_ifs_ens"),
                abridor_zarr=_abridor_teste,
                url_goes19_s3=f"{srv.url_base}/glm",
                horas_glm=(0,),
                url_inpe_merge=f"{srv.url_base}/merge",
                horas_inpe_merge=(0,),
            )
        )

    assert len(proxies_vistos) == 2
    assert all(p is not None and p.startswith("http://127.0.0.1:") for p in proxies_vistos)

    assert res_dl["open_meteo"] == {"ecmwf_ifs025": 1, "dwd_icon": 0}
    assert res_dl["open_meteo_convectivo"] == {"ecmwf_ifs025": 1, "dwd_icon": 0}
    assert res_dl["dynamical_obs"] == {"nasa_imerg_late": 1}
    assert res_dl["dynamical_previsoes"] == {"ecmwf_ifs_ens": 1}
    assert res_dl["goes19_glm"]["dias_baixados"] == 1
    assert res_dl["inpe_merge"]["dias_baixados"] == 1
    assert res_dl["pardig"]["dias_baixados"] == 1
    assert res_dl["weathernext"]["dias_baixados"] == 1
    assert res_dl["cemaden"]["status"] == "aguardando_csvs_manuais"

    with pytest.raises(ValueError, match="Partição inválida"):
        asyncio.run(executar_download_completo(particao_indice=2, total_particoes=2))
