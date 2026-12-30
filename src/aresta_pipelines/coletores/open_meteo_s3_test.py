# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor Open-Meteo S3 (`HttpxRangeFs` + `OmFileReaderAsync`)."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest

from aresta_pipelines.coletores.open_meteo_s3 import (
    LIMITE_MAX_RADIACAO_SOLAR_WM2,
    HttpxRangeFs,
    agrupar_faixas_por_chunk,
    coletar_dia_open_meteo,
    sanitizar_variavel_open_meteo,
)
from aresta_pipelines.configuracao import DefinicaoModeloOpenMeteo
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_arquivo_om_bytes,
    gerar_xml_list_bucket_s3,
)


def test_agrupar_faixas_por_chunk_trata_vazio_e_mescla_lacunas():
    assert agrupar_faixas_por_chunk([], chunk_x=10) == []
    faixas = agrupar_faixas_por_chunk([32, 2, 14, 105, 108], chunk_x=10, gap_max_chunks=2)
    assert len(faixas) == 2
    assert (faixas[0][0], faixas[0][1]) == (2, 32)
    assert (faixas[1][0], faixas[1][1]) == (105, 108)


def test_httpx_range_fs_cacheia_blocos_cruza_fronteira_faz_retry_e_propaga_404():
    srv = ServidorHttpFake()
    dados = bytes(range(256)) * 4  # 1024 bytes
    srv.registrar("/binario.om", dados)
    srv.programar_falhas("/binario.om", [503])

    async def _executar() -> None:
        async with httpx.AsyncClient(timeout=10.0) as cli:
            fs = HttpxRangeFs(cli, asyncio.Semaphore(4), tamanho_bloco=128, atraso_retry_s=0.0)
            info = await fs._info(f"{srv.url_base}/binario.om")
            assert info["size"] == 1024

            # Leitura vazia
            assert await fs._cat_file(f"{srv.url_base}/binario.om", start=10, end=10) == b""

            # Leitura dentro de 1 bloco (e retry no primeiro GET)
            srv.programar_falhas("/binario.om", [503])
            p1 = await fs._cat_file(f"{srv.url_base}/binario.om", start=10, end=30)
            assert p1 == dados[10:30]

            # Leitura cruzando múltiplos blocos (120..260 cruza blocos 0, 1, 2; bloco 0 já em cache!)
            p2 = await fs._cat_file(f"{srv.url_base}/binario.om", start=120, end=260)
            assert p2 == dados[120:260]

            # Leitura muito grande (> 4 * tamanho_bloco) vai direto sem cachear bloco
            p3 = await fs._cat_file(f"{srv.url_base}/binario.om", start=0, end=900)
            assert p3 == dados[0:900]

            # 404 em _size e em _buscar_range_http
            fs404 = HttpxRangeFs(cli, asyncio.Semaphore(4), atraso_retry_s=0.0)
            with pytest.raises(FileNotFoundError):
                await fs404._size(f"{srv.url_base}/ausente.om")
            with pytest.raises(FileNotFoundError):
                await fs404._buscar_range_http(f"{srv.url_base}/ausente.om", 0, 10)

    with srv:
        asyncio.run(_executar())


def _salvar_celulas(path: Path, registros: list[tuple[str, int, int]]) -> Path:
    df = pl.DataFrame(
        {
            "celula_id": [r[0] for r in registros],
            "idx_y": [r[1] for r in registros],
            "idx_x": [r[2] for r in registros],
        }
    )
    df.write_parquet(path)
    return path


def test_coletar_dia_open_meteo_2d_e_1d_sanitiza_chuva_negativa_e_retoma_idempotente(tmp_path: Path):
    srv = ServidorHttpFake()

    # 1. Modelo 2D regular com 2 rodadas (0000Z completa com 1 var ausente; 0600Z sem meta.json 404)
    rota_lista = "/?list-type=2&prefix=data_run/ecmwf_ifs025/2026/12/20/&delimiter=/"
    srv.registrar(
        rota_lista,
        gerar_xml_list_bucket_s3(
            [
                "data_run/ecmwf_ifs025/2026/12/20/0000Z/",
                "data_run/ecmwf_ifs025/2026/12/20/0600Z/",
            ]
        ),
    )
    srv.programar_falhas(rota_lista, [503])

    meta_2d = {
        "reference_time": "2026-12-20T00:00:00Z",
        "created_at": "2026-12-20T06:30:00Z",
        "valid_times": ["2026-12-20T00:00Z", "2026-12-20T03:00Z", "2026-12-20T06:00Z"],
    }
    srv.registrar("/data_run/ecmwf_ifs025/2026/12/20/0000Z/meta.json", json.dumps(meta_2d).encode())
    # temperature_2m tem 3 passos (0, 3, 6 h); precipitation e shortwave_radiation têm 2 intervalos (0, 3 h):
    # índice 0 DEVE permanecer ancorado em valid_times[0] (00:00Z, lead=0) sem deslocamento off-by-1!
    arr_temp = np.full((4, 6, 3), 20.0, dtype=np.float32)
    arr_temp[1, 2, :] = [21.0, 24.0, 26.0]
    srv.registrar(
        "/data_run/ecmwf_ifs025/2026/12/20/0000Z/temperature_2m.om",
        gerar_arquivo_om_bytes(arr_temp, chunks=[1, 3, 3]),
    )
    arr_p = np.zeros((4, 6, 2), dtype=np.float32)
    arr_p[1, 2, :] = [-0.5, 4.2]
    arr_p[2, 4, :] = [0.0, 1.5]
    srv.registrar(
        "/data_run/ecmwf_ifs025/2026/12/20/0000Z/precipitation.om",
        gerar_arquivo_om_bytes(arr_p, chunks=[1, 3, 2]),
    )
    arr_rad = np.zeros((4, 6, 2), dtype=np.float32)
    arr_rad[1, 2, :] = [-5.0, 3333.0]
    arr_rad[2, 4, :] = [650.0, 800.0]
    srv.registrar(
        "/data_run/ecmwf_ifs025/2026/12/20/0000Z/shortwave_radiation.om",
        gerar_arquivo_om_bytes(arr_rad, chunks=[1, 3, 2]),
    )

    spec_2d = DefinicaoModeloOpenMeteo(
        "ecmwf_ifs025",
        "regular_wgs84",
        ("temperature_2m", "precipitation", "shortwave_radiation", "variavel_404"),
        date(2026, 9, 24),
    )
    cel_2d = _salvar_celulas(tmp_path / "cel2d.parquet", [("c1", 1, 2), ("c2", 2, 4)])

    # 2. Modelo 1D icosaédrico e O1280
    srv.registrar(
        "/?list-type=2&prefix=data_run/dwd_icon_global_native/2026/12/20/&delimiter=/",
        gerar_xml_list_bucket_s3(["data_run/dwd_icon_global_native/2026/12/20/1200Z/"]),
    )
    meta_1d = {
        "reference_time": "2026-12-20T12:00:00Z",
        "created_at": "2026-12-20T18:00:00Z",
        "valid_times": ["2026-12-20T12:00Z", "2026-12-20T13:00Z"],
    }
    srv.registrar("/data_run/dwd_icon_global_native/2026/12/20/1200Z/meta.json", json.dumps(meta_1d).encode())
    arr_t = np.zeros((1, 8, 2), dtype=np.float32)
    arr_t[0, 3, :] = [22.0, 23.5]
    srv.registrar(
        "/data_run/dwd_icon_global_native/2026/12/20/1200Z/temperature_2m.om",
        gerar_arquivo_om_bytes(arr_t, chunks=[1, 4, 2]),
    )
    spec_1d = DefinicaoModeloOpenMeteo(
        "dwd_icon_global_native", "icon_icosaedrica", ("temperature_2m",), date(2026, 10, 3)
    )
    cel_1d = _salvar_celulas(tmp_path / "cel1d.parquet", [("i3", 0, 3)])

    # 3. Modelo O1280 sem variáveis presentes (status "vazio") e com valid_times vazio
    srv.registrar(
        "/?list-type=2&prefix=data_run/ecmwf_ifs/2026/12/20/&delimiter=/",
        gerar_xml_list_bucket_s3(
            [
                "data_run/ecmwf_ifs/2026/12/20/0000Z/",
                "data_run/ecmwf_ifs/2026/12/20/1200Z/",
            ]
        ),
    )
    srv.registrar(
        "/data_run/ecmwf_ifs/2026/12/20/0000Z/meta.json",
        json.dumps({"reference_time": "2026-12-20T00:00:00Z", "created_at": "2026-12-20T06:00:00Z", "valid_times": []}).encode(),
    )
    srv.registrar(
        "/data_run/ecmwf_ifs/2026/12/20/1200Z/meta.json",
        json.dumps(meta_1d).encode(),
    )
    spec_o1280 = DefinicaoModeloOpenMeteo("ecmwf_ifs", "ecmwf_o1280", ("precipitation",), date(2026, 9, 24))

    with srv:
        r2d = asyncio.run(
            coletar_dia_open_meteo(
                modelo_id="ecmwf_ifs025",
                dia=date(2026, 12, 20),
                caminho_celulas=cel_2d,
                dir_saida=tmp_path / "out_2d",
                url_base_s3=srv.url_base,
                especificacao_override=spec_2d,
                atraso_retry_s=0.0,
            )
        )
        r2d_dup = asyncio.run(
            coletar_dia_open_meteo(
                modelo_id="ecmwf_ifs025",
                dia=date(2026, 12, 20),
                caminho_celulas=cel_2d,
                dir_saida=tmp_path / "out_2d",
                url_base_s3=srv.url_base,
                especificacao_override=spec_2d,
                atraso_retry_s=0.0,
            )
        )
        r1d = asyncio.run(
            coletar_dia_open_meteo(
                modelo_id="dwd_icon_global_native",
                dia=date(2026, 12, 20),
                caminho_celulas=cel_1d,
                dir_saida=tmp_path / "out_1d",
                rodadas_filtro=("1200Z",),
                url_base_s3=srv.url_base,
                especificacao_override=spec_1d,
                atraso_retry_s=0.0,
            )
        )
        r_sem = asyncio.run(
            coletar_dia_open_meteo(
                modelo_id="dwd_icon_global_native",
                dia=date(2026, 12, 20),
                caminho_celulas=cel_1d,
                dir_saida=tmp_path / "out_sem",
                rodadas_filtro=("1800Z",),
                url_base_s3=srv.url_base,
                especificacao_override=spec_1d,
                atraso_retry_s=0.0,
            )
        )
        r_vazio = asyncio.run(
            coletar_dia_open_meteo(
                modelo_id="ecmwf_ifs",
                dia=date(2026, 12, 20),
                caminho_celulas=cel_1d,
                dir_saida=tmp_path / "out_vazio",
                url_base_s3=srv.url_base,
                especificacao_override=spec_o1280,
                atraso_retry_s=0.0,
            )
        )

    assert r2d["status"] == "ok" and r2d["latencias_h"] == [6.5]
    assert r2d_dup["status"] == "ja_existente"
    assert r1d["status"] == "ok" and r1d["total_linhas"] == 2
    assert r_sem["status"] == "sem_rodadas"
    assert r_vazio["status"] == "vazio"

    df_2d = pl.read_parquet(tmp_path / "out_2d" / "ano=2026" / "mes=12" / "dia=20" / "dados.parquet")
    assert df_2d["lead_hours"].to_list() == [0, 3, 6, 0, 3, 6]
    c1 = df_2d.filter(pl.col("celula_id") == "c1")
    assert c1["precipitation"][0] == 0.0  # -0.5 clampado
    assert abs(c1["precipitation"][1] - 4.2) < 0.05
    assert np.isnan(c1["precipitation"][2])  # passo final preenchido com NaN sem deslocar lead_hours
    assert c1["shortwave_radiation"][0] == 0.0  # -5.0 clampado
    assert np.isnan(c1["shortwave_radiation"][1])  # spike 3333 W/m² anulado (> 1400 W/m²)
    assert abs(c1["temperature_2m"][0] - 21.0) < 0.1
    assert abs(c1["temperature_2m"][2] - 26.0) < 0.1

    rad_san = sanitizar_variavel_open_meteo(
        "shortwave_radiation", np.array([-1.0, 500.0, LIMITE_MAX_RADIACAO_SOLAR_WM2 + 1.0, np.nan], dtype=np.float32)
    )
    assert rad_san[0] == 0.0 and rad_san[1] == 500.0 and np.isnan(rad_san[2]) and np.isnan(rad_san[3])
