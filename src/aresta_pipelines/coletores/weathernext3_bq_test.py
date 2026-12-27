# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do estimador `dryRun` BigQuery para o WeatherNext 3."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from aresta_pipelines.coletores.weathernext3_bq import (
    executar_dry_run_weathernext_bq,
    listar_inits_principais,
)
from aresta_pipelines.fakes.cliente_bigquery_fake import ClienteBigQueryFake


def test_listar_inits_principais_gera_4_rodadas_por_dia_em_utc():
    inits = listar_inits_principais(date(2026, 12, 20), date(2026, 12, 21))
    assert len(inits) == 8
    assert inits[0].hour == 0 and inits[-1].hour == 18


def test_executar_dry_run_weathernext_bq_calcula_gib_multipoint_e_bbox(tmp_path: Path):
    cel_path = tmp_path / "wn3.parquet"
    pl.DataFrame(
        {"celula_id": ["g0.1:-19.900,-43.900"], "lat_celula": [-19.9], "lon_celula": [-43.9]}
    ).write_parquet(cel_path)

    fake_bq = ClienteBigQueryFake(bytes_por_consulta=4 * 1024**3)
    res = executar_dry_run_weathernext_bq(
        data_inicio=date(2026, 12, 20),
        data_fim=date(2026, 12, 20),
        caminho_celulas=cel_path,
        cliente=fake_bq,
    )

    assert res["total_rodadas"] == 4
    assert res["total_celulas_0p1"] == 1
    assert res["multipoint_recorte_a"]["gib_processados"] == 4.0
    assert res["bbox_brasil"]["gib_processados"] == 4.0
    assert len(fake_bq.consultas_registradas) == 2
    assert "MULTIPOINT((-43.9000 -19.9000))" in fake_bq.consultas_registradas[0][0]
    assert "ST_INTERSECTS" in fake_bq.consultas_registradas[1][0]
