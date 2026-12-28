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
    gerar_shard_weathernext_zarr,
    gerar_xml_list_bucket_s3,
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
    pl.DataFrame({"celula_id": ["y1_x2"], "idx_y": [1], "idx_x": [2]}).write_parquet(
        dir_cel / "ecmwf_ifs025.parquet"
    )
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
    srv.registrar(
        "/data_run/ecmwf_ifs025/2026/12/20/1200Z/precipitation.om",
        gerar_arquivo_om_bytes(arr, chunks=[1, 4, 2]),
    )

    # PARDIG-NRT quadro 00:00
    srv.registrar(
        "/pardig/20261220T000000/predictions.zarr/precipitation/c/0/0",
        gerar_chunk_pardig_zstd({(700, 3160): 0.02}),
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

        # Download completo (testa também filtragem fora da janela do modelo em 2026-12-20 para dwd_icon)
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
            )
        )

    assert res_dl["open_meteo"] == {"ecmwf_ifs025": 1, "dwd_icon": 0}
    assert res_dl["pardig"]["dias_baixados"] == 1
    assert res_dl["weathernext"]["dias_baixados"] == 1
    assert res_dl["cemaden"]["status"] == "aguardando_csvs_manuais"

    with pytest.raises(ValueError, match="Partição inválida"):
        asyncio.run(executar_download_completo(particao_indice=2, total_particoes=2))
