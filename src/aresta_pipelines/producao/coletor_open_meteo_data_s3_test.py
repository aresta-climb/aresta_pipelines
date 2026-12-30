# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor de produção `s3://openmeteo/data/` com arquivos `.om` reais."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_arquivo_om_bytes,
    gerar_coordinates_om_bytes,
)
from aresta_pipelines.producao.coletor_open_meteo_data_s3 import (
    FONTES_OPEN_METEO_DATA_S3,
    DefinicaoFonteDataS3,
    _mapear_celulas_modelo_nao_regular,
    calcular_chunks_janela,
    coletar_modelo_open_meteo_data_s3,
)
from aresta_pipelines.producao.pontos_producao import PontoProducao


def test_catalogo_e_calculo_de_chunks_cobrem_todos_os_modelos_ativos():
    ids = {f.modelo_id for f in FONTES_OPEN_METEO_DATA_S3}
    assert "dwd_icon" not in ids  # Legado desativado
    assert {
        "ecmwf_ifs",
        "ncep_aigfs025",
        "ncep_aigefs025_ensemble_mean",
        "ncep_hgefs025_ensemble_mean",
        "dwd_icon_global_eps_native",
        "google_weathernext2_ensemble",
    } <= ids

    # Cruzamento entre 2 chunks (chunk 10 e chunk 11)
    dt = 3600
    ctl = 10
    init_ts = 10 * dt * ctl + 8 * dt  # índice 8 do chunk 10
    end_ts = init_ts + 4 * dt
    blocos = calcular_chunks_janela(init_ts, end_ts, dt, ctl, horizonte_horas=4)
    assert blocos == [(10, 8, 10, 360_000), (11, 0, 2, 396_000)]


def test_coletar_modelo_open_meteo_data_s3_regular_e_icosaedrica_publica_r2_isolado(tmp_path: Path):
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    dt_s = 3600
    ctl = 4
    init_ts = int(datetime(2026, 12, 28, 12, 0, tzinfo=UTC).timestamp())
    c_idx = init_ts // (dt_s * ctl)
    meta = {
        "temporal_resolution_seconds": dt_s,
        "chunk_time_length": ctl,
        "last_run_initialisation_time": init_ts,
        "last_run_availability_time": init_ts + 3600,
        "data_end_time": init_ts + 2 * dt_s,
    }

    # 1. Modelo regular 4x8 com 2 variáveis (1 existente, 1 404 ignorada)
    srv.registrar("/data/reg_teste/static/meta.json", json.dumps(meta).encode())
    arr_reg = np.full((4, 8, ctl), 22.5, dtype=np.float32)
    srv.registrar(
        f"/data/reg_teste/temperature_2m/chunk_{c_idx}.om",
        gerar_arquivo_om_bytes(arr_reg, chunks=[1, 8, ctl]),
    )

    # 2. Modelo icosaédrico 1D com coordinates.om (testa ramo não regular + leitura pontual > 256)
    srv.registrar("/data/ico_teste/static/meta.json", json.dumps(meta).encode())
    n_ico = 400
    lats_ico = [-19.35] + [0.0] * (n_ico - 2) + [-22.95]
    lons_ico = [-43.62] + [0.0] * (n_ico - 2) + [-43.21]
    srv.registrar("/data/ico_teste/static/coordinates.om", gerar_coordinates_om_bytes(lats_ico, lons_ico))
    arr_ico = np.full((1, n_ico, ctl), 80.0, dtype=np.float32)
    srv.registrar(
        f"/data/ico_teste/precipitation_probability/chunk_{c_idx}.om",
        gerar_arquivo_om_bytes(arr_ico, chunks=[1, 100, ctl]),
    )

    # 3. Modelo sem chunks disponíveis no S3
    srv.registrar("/data/vazio_teste/static/meta.json", json.dumps(meta).encode())

    pub = [PontoProducao("publico", -19.35, -43.62)]
    cal = [PontoProducao("calibracao", 45.0, 90.0)]  # célula bem distante para garantir exclusividade

    spec_reg = DefinicaoFonteDataS3("reg_teste", "regular_wgs84", ("temperature_2m", "ausente"), 45.0)
    spec_ico = DefinicaoFonteDataS3("ico_teste", "icon_icosaedrica", ("precipitation_probability",), 0.25)
    spec_vazio = DefinicaoFonteDataS3("vazio_teste", "regular_wgs84", ("temperature_2m",), 1.0)
    spec_404 = DefinicaoFonteDataS3("inexistente", "regular_wgs84", ("temperature_2m",), 1.0)

    with srv:
        # 404 de meta.json
        assert asyncio.run(
            coletar_modelo_open_meteo_data_s3(spec_404, 0, pub, cal, r2, tmp_path, url_base_s3=srv.url_base, atraso_retry_s=0.01)
        )["status"] == "meta_ausente"

        # Sem rodada nova
        assert asyncio.run(
            coletar_modelo_open_meteo_data_s3(spec_reg, init_ts, pub, cal, r2, tmp_path, url_base_s3=srv.url_base)
        )["status"] == "sem_rodada_nova"

        # Sem chunks disponíveis
        assert asyncio.run(
            coletar_modelo_open_meteo_data_s3(spec_vazio, 0, pub, cal, r2, tmp_path, url_base_s3=srv.url_base, atraso_retry_s=0.01)
        )["status"] == "sem_chunks_disponiveis"

        # Sem pontos
        assert asyncio.run(
            coletar_modelo_open_meteo_data_s3(spec_reg, 0, [], [], r2, tmp_path, url_base_s3=srv.url_base, atraso_retry_s=0.01)
        )["status"] == "sem_pontos"

        # Coleta regular apenas com pontos públicos (sem células de calibração)
        r_so_pub = asyncio.run(
            coletar_modelo_open_meteo_data_s3(spec_reg, 0, pub, [], r2, tmp_path, url_base_s3=srv.url_base, atraso_retry_s=0.01)
        )
        assert len(r_so_pub["chaves"]) == 1

        # Coleta regular completa (publico + calibracao)
        r_reg = asyncio.run(
            coletar_modelo_open_meteo_data_s3(spec_reg, 0, pub, cal, r2, tmp_path, url_base_s3=srv.url_base, atraso_retry_s=0.01)
        )
        # Coleta icosaédrica (inclui ponto cal duplicado com pub + ponto cal distante >256 índices!)
        r_ico = asyncio.run(
            coletar_modelo_open_meteo_data_s3(
                spec_ico,
                0,
                pub,
                [PontoProducao("calibracao", -19.35, -43.62), PontoProducao("calibracao", -22.95, -43.21)],
                r2,
                tmp_path,
                url_base_s3=srv.url_base,
                atraso_retry_s=0.01,
            )
        )
        # Mapeamento O1280 (ECMWF IFS 9 km)
        o_pub, o_cal = _mapear_celulas_modelo_nao_regular(
            DefinicaoFonteDataS3("ecmwf_ifs", "ecmwf_o1280", ("temperature_2m",), 0.09),
            pub,
            [PontoProducao("calibracao", -19.35, -43.62), PontoProducao("calibracao", -22.95, -43.21)],
            tmp_path,
            srv.url_base,
        )
        assert len(o_pub) == 1 and len(o_cal) == 1

    assert r_reg["status"] == "ok"
    assert len(r_reg["chaves"]) == 2
    assert r_reg["chaves"][0].startswith("v2/previsoes/estendido/ano=2026/mes=12/dia=28/reg_teste_")
    assert r_reg["chaves"][1].startswith("v2/calibracao/previsoes/estendido/ano=2026/mes=12/dia=28/reg_teste_")

    df_pub = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_reg["chaves"][0])))
    assert df_pub.height >= 2
    assert abs(float(df_pub["temperature_2m"][0]) - 22.5) < 0.1

    assert r_ico["status"] == "ok"
    df_ico = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_ico["chaves"][0])))
    assert abs(float(df_ico["precipitation_probability"][0]) - 80.0) < 0.5


def test_coletar_modelo_open_meteo_data_s3_alinha_com_nan_quando_variavel_tem_chunk_ausente(tmp_path: Path):
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    dt_s = 3600
    ctl = 4
    # Inicia no passo 2 do chunk c_idx e cruza para c_idx + 1 (2 chunks na janela)
    c_idx = 100
    init_ts = c_idx * dt_s * ctl + 2 * dt_s
    meta = {
        "temporal_resolution_seconds": dt_s,
        "chunk_time_length": ctl,
        "last_run_initialisation_time": init_ts,
        "last_run_availability_time": init_ts + 600,
        "data_end_time": init_ts + 4 * dt_s,
    }
    srv.registrar("/data/ukmo_parcial/static/meta.json", json.dumps(meta).encode())
    srv.registrar(
        f"/data/ukmo_parcial/temperature_2m/chunk_{c_idx}.om",
        gerar_arquivo_om_bytes(np.full((4, 8, ctl), 20.0, dtype=np.float32), chunks=[1, 8, ctl]),
    )
    srv.registrar(
        f"/data/ukmo_parcial/temperature_2m/chunk_{c_idx + 1}.om",
        gerar_arquivo_om_bytes(np.full((4, 8, ctl), 25.0, dtype=np.float32), chunks=[1, 8, ctl]),
    )
    # shortwave_radiation só existe no 1º chunk com valores negativos e spike > 1400 W/m² (caso real out/2026!)
    arr_sw = np.full((4, 8, ctl), 400.0, dtype=np.float32)
    arr_sw[:, :, 2] = -3.0
    arr_sw[:, :, 3] = 3333.0
    srv.registrar(
        f"/data/ukmo_parcial/shortwave_radiation/chunk_{c_idx}.om",
        gerar_arquivo_om_bytes(arr_sw, chunks=[1, 8, ctl]),
    )

    spec = DefinicaoFonteDataS3(
        "ukmo_parcial", "regular_wgs84", ("temperature_2m", "shortwave_radiation"), 45.0
    )
    pub = [PontoProducao("publico", -19.35, -43.62)]

    with srv:
        res = asyncio.run(
            coletar_modelo_open_meteo_data_s3(
                spec, 0, pub, [], r2, tmp_path, horizonte_horas=4, url_base_s3=srv.url_base, atraso_retry_s=0.01
            )
        )

    assert res["status"] == "ok"
    df = pl.read_parquet(io.BytesIO(r2.baixar_objeto(res["chaves"][0])))
    assert df.height == 4
    sw = df["shortwave_radiation"].to_list()
    assert sw[0] == 0.0  # -3.0 clampado para 0
    assert np.isnan(sw[1])  # spike 3333 W/m² anulado (> 1400 W/m²)
    assert np.isnan(sw[2]) and np.isnan(sw[3])
