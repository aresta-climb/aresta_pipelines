# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais da biblioteca compartilhada de resumo de ensembles."""

from __future__ import annotations

import io
from datetime import UTC, datetime

import numpy as np
import polars as pl

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.producao.pontos_producao import CelulaProducao
from aresta_pipelines.producao.resumo_ensemble import (
    montar_dataframe_resumo_ensemble,
    publicar_parquets_ensemble_r2,
)


def test_montar_dataframe_resumo_ensemble_calcula_quantis_probabilidades_membros_e_ignora_nan():
    init_ts = int(datetime(2026, 12, 29, 0, 0, tzinfo=UTC).timestamp())
    avail_ts = init_ts + 7200
    valid_s = np.array([init_ts, init_ts + 3 * 3600], dtype=np.int64)
    cels = [
        CelulaProducao("lat-19.5000_lon-43.5000", "publico", 10, 20, -19.5, -43.5),
        CelulaProducao("lat-22.5000_lon-43.0000", "publico", 11, 21, -22.5, -43.0),
    ]

    # Matriz (M=3, T=2, C=2): passo 0 tem NaN total na célula 1 e parcial na célula 0
    chuva = np.array(
        [
            [[0.0, np.nan], [0.54, 0.0]],
            [[np.nan, np.nan], [5.04, 2.0]],
            [[np.nan, np.nan], [12.04, 15.0]],
        ],
        dtype=np.float32,
    )
    temp = np.array(
        [
            [[np.nan, 20.0], [22.0, 21.0]],
            [[np.nan, 22.0], [24.0, 23.0]],
            [[np.nan, 24.0], [26.0, 25.0]],
        ],
        dtype=np.float32,
    )
    ur = np.full((3, 2, 2), 70.0, dtype=np.float32)
    vento = np.array(
        [
            [[10.0, 5.0], [15.0, 8.0]],
            [[20.0, 10.0], [25.0, 12.0]],
            [[30.0, 15.0], [35.0, 16.0]],
        ],
        dtype=np.float32,
    )
    cape = np.array(
        [
            [[100.0, 0.0], [600.0, 400.0]],
            [[200.0, 0.0], [1200.0, 800.0]],
            [[300.0, 0.0], [1800.0, 1500.0]],
        ],
        dtype=np.float32,
    )

    df = montar_dataframe_resumo_ensemble(
        celulas=cels,
        init_ts=init_ts,
        avail_ts=avail_ts,
        valid_s=valid_s,
        chuva_mm=chuva,
        temp_c=temp,
        ponto_orvalho_c=temp - np.float32(4.0),
        umidade_relativa_pct=ur,
        vento_kmh=vento,
        radiacao_solar_wm2=np.full((3, 2, 2), 420.0, dtype=np.float32),
        cape_jkg=cape,
    )

    assert df.height == 4
    c0_t1 = df.filter((pl.col("celula_id") == cels[0].celula_id) & (pl.col("lead_hours") == 3))
    assert abs(float(c0_t1["prob_chuva_0p2mm"][0]) - 1.0) < 1e-4
    assert abs(float(c0_t1["prob_chuva_2mm"][0]) - (2.0 / 3.0)) < 1e-3
    assert abs(float(c0_t1["prob_chuva_10mm"][0]) - (1.0 / 3.0)) < 1e-3
    assert c0_t1["chuva_membros_mm"][0].to_list() == [
        float(np.float32(0.5)),
        float(np.float32(5.0)),
        float(np.float32(12.0)),
    ]
    assert abs(float(c0_t1["temp_p50_c"][0]) - 24.0) < 1e-4
    assert abs(float(c0_t1["ponto_orvalho_c"][0]) - 20.0) < 1e-4
    assert abs(float(c0_t1["ponto_orvalho_spread_c"][0]) - float(c0_t1["temp_spread_c"][0])) < 1e-4
    assert abs(float(c0_t1["radiacao_solar_wm2"][0]) - 420.0) < 1e-4
    assert abs(float(c0_t1["umidade_relativa_pct"][0]) - 70.0) < 1e-4
    assert abs(float(c0_t1["vento_kmh"][0]) - 25.0) < 1e-4
    assert abs(float(c0_t1["cape_max"][0]) - 1800.0) < 1e-4
    assert abs(float(c0_t1["prob_cape_500"][0]) - 1.0) < 1e-4
    assert abs(float(c0_t1["prob_cape_1000"][0]) - (2.0 / 3.0)) < 1e-3

    # Célula 1 no passo 0 tinha NaN em todos os membros de chuva -> deve preservar NaN
    c1_t0 = df.filter((pl.col("celula_id") == cels[1].celula_id) & (pl.col("lead_hours") == 0))
    assert np.isnan(float(c1_t0["chuva_mm"][0]))
    assert np.isnan(float(c1_t0["prob_chuva_0p2mm"][0]))


def test_publicar_parquets_ensemble_r2_separa_publico_e_calibracao_e_ignora_escopo_vazio():
    init_ts = int(datetime(2026, 12, 29, 12, 0, tzinfo=UTC).timestamp())
    valid_s = np.array([init_ts + 3600], dtype=np.int64)
    cels_pub = [CelulaProducao("c_pub", "publico", 0, 0, -19.5, -43.5)]
    cels_cal = [CelulaProducao("c_cal", "calibracao", 0, 1, -22.5, -43.0)]
    cape = np.full((2, 1, 2), 900.0, dtype=np.float32)

    r2 = ClienteR2Fake()
    chaves = publicar_parquets_ensemble_r2(
        fonte_id="ncep_gefs025_cape",
        cels_pub=cels_pub,
        cels_cal=cels_cal,
        init_ts=init_ts,
        avail_ts=init_ts + 3600,
        valid_s=valid_s,
        cliente_r2=r2,
        cape_jkg=cape,
    )
    assert chaves == [
        "v2/previsoes/ensembles/ano=2026/mes=12/dia=29/ncep_gefs025_cape_20261229T120000Z.parquet",
        "v2/calibracao/previsoes/ensembles/ano=2026/mes=12/dia=29/ncep_gefs025_cape_20261229T120000Z.parquet",
    ]
    df_pub = pl.read_parquet(io.BytesIO(r2.baixar_objeto(chaves[0])))
    assert df_pub.height == 1
    assert "chuva_mm" not in df_pub.columns
    assert abs(float(df_pub["cape_media"][0]) - 900.0) < 1e-4

    # Apenas público (calibração vazia) -> grava apenas 1 arquivo
    r2_so_pub = ClienteR2Fake()
    chaves_pub = publicar_parquets_ensemble_r2(
        fonte_id="ncep_gefs025_cape",
        cels_pub=cels_pub,
        cels_cal=[],
        init_ts=init_ts,
        avail_ts=init_ts + 3600,
        valid_s=valid_s,
        cliente_r2=r2_so_pub,
        cape_jkg=cape[:, :, :1],
    )
    assert len(chaves_pub) == 1
