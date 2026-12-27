# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor assíncrono PARDIG-NRT (`0,10°`, 15 min)."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import zstandard as zstd

from aresta_pipelines.coletores.pardig_nrt import coletar_dia_pardig_nrt
from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake, gerar_chunk_pardig_zstd


def test_coletar_dia_pardig_nrt_extrai_recorte_brasil_trata_404_retry_e_idempotencia(tmp_path: Path):
    srv = ServidorHttpFake()
    # Quadro 00:00 com chuva dentro do Brasil (lat=-20.0 -> 700, lon=-44.0 -> 3160) e fora do Brasil (lat=40 -> 1300)
    # 0.01 m/h * 250 = 2.5 mm em 15 min
    chunk_com_chuva = gerar_chunk_pardig_zstd({(700, 3160): 0.01, (1300, 100): 0.5})
    # Quadro 00:15 completamente seco (0 mm)
    chunk_seco = gerar_chunk_pardig_zstd({})
    # Quadro 00:30 ausente (404)

    rota_q0 = "/20261220T000000/predictions.zarr/precipitation/c/0/0"
    rota_q1 = "/20261220T001500/predictions.zarr/precipitation/c/0/0"
    srv.registrar(rota_q0, chunk_com_chuva)
    srv.programar_falhas(rota_q0, [503])  # Testa retry transitório
    srv.registrar(rota_q1, chunk_seco)

    with srv:
        res = asyncio.run(
            coletar_dia_pardig_nrt(
                dia=date(2026, 12, 20),
                dir_saida=tmp_path,
                url_base=srv.url_base,
                total_quadros=3,
                atraso_retry_s=0.0,
            )
        )
        # Re-execução idempotente sem baixar novamente
        res_dup = asyncio.run(
            coletar_dia_pardig_nrt(
                dia=date(2026, 12, 20),
                dir_saida=tmp_path,
                url_base=srv.url_base,
                total_quadros=3,
                atraso_retry_s=0.0,
            )
        )

    assert res["status"] == "ok"
    assert res["quadros_ok"] == 2
    assert res["quadros_ausentes"] == 1
    assert res["linhas_positivas"] == 1
    assert res_dup["status"] == "ja_existente"

    pasta = tmp_path / "ano=2026" / "mes=12" / "dia=20"
    df_d = pl.read_parquet(pasta / "dados.parquet")
    assert df_d.height == 1
    assert (df_d["idx_lat"][0], df_d["idx_lon"][0]) == (700, 3160)
    assert abs(df_d["chuva_mm"][0] - 2.5) < 1e-4

    df_q = pl.read_parquet(pasta / "quadros.parquet")
    assert df_q["status"].to_list() == ["ok", "ok", "ausente_404"]


def test_coletar_dia_pardig_nrt_grava_parquet_vazio_em_dia_seco_e_falha_em_chunk_corrompido(tmp_path: Path):
    srv = ServidorHttpFake()
    srv.registrar("/20261221T000000/predictions.zarr/precipitation/c/0/0", gerar_chunk_pardig_zstd({}))
    srv.registrar(
        "/20261222T000000/predictions.zarr/precipitation/c/0/0",
        zstd.ZstdCompressor().compress(b"curto"),
    )

    with srv:
        res_seco = asyncio.run(
            coletar_dia_pardig_nrt(
                dia=date(2026, 12, 21),
                dir_saida=tmp_path,
                url_base=srv.url_base,
                total_quadros=1,
                atraso_retry_s=0.0,
            )
        )
        assert res_seco["linhas_positivas"] == 0
        assert pl.read_parquet(tmp_path / "ano=2026" / "mes=12" / "dia=21" / "dados.parquet").height == 0

        with pytest.raises(ValueError, match="tamanho inválido"):
            asyncio.run(
                coletar_dia_pardig_nrt(
                    dia=date(2026, 12, 22),
                    dir_saida=tmp_path,
                    url_base=srv.url_base,
                    total_quadros=1,
                    atraso_retry_s=0.0,
                )
            )
