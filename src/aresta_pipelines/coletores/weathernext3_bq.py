# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Estimativa (`dryRun`) do Google DeepMind WeatherNext 3 no BigQuery."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Protocol

import polars as pl
from google.cloud import bigquery

from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    DIR_PARQUET_MALHA,
    HORIZONTE_ANALISE_HORAS,
    PROJETO_GCP_WEATHERNEXT,
    TABELA_BQ_WEATHERNEXT,
)


class TrabalhoBigQueryProtocolo(Protocol):
    """Contrato mínimo de um Job BigQuery retornado por `query()`."""

    total_bytes_processed: int | None


class ClienteBigQueryProtocolo(Protocol):
    """Contrato mínimo do cliente BigQuery para injeção determinística sem mocks."""

    def query(self, query: str, job_config: bigquery.QueryJobConfig) -> TrabalhoBigQueryProtocolo: ...


def _montar_wkt_multipoint(df_celulas: pl.DataFrame) -> str:
    pares = [
        f"({lon:.4f} {lat:.4f})"
        for lat, lon in zip(
            df_celulas["lat_celula"].to_list(),
            df_celulas["lon_celula"].to_list(),
            strict=True,
        )
    ]
    return f"MULTIPOINT({','.join(pares)})"


def _montar_sql_weathernext(
    tabela: str,
    wkt_multipoint: str,
    usar_bbox_simples: bool = False,
) -> str:
    filtro_espacial = (
        "ST_INTERSECTS(t.geography, ST_MAKEPOLYGON(ST_MAKELINE(["
        "ST_GEOGPOINT(-74.1, -34.1), ST_GEOGPOINT(-34.4, -34.1), "
        "ST_GEOGPOINT(-34.4, 5.6), ST_GEOGPOINT(-74.1, 5.6), ST_GEOGPOINT(-74.1, -34.1)])))"
        if usar_bbox_simples
        else f"ST_DWITHIN(t.geography, ST_GEOGFROMTEXT('{wkt_multipoint}'), 1000)"
    )
    return f"""
SELECT
  FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%SZ', t.init_time) AS init_time_utc,
  ST_X(t.geography) AS lon,
  ST_Y(t.geography) AS lat,
  ARRAY(
    SELECT AS STRUCT
      f.hours,
      f.temperature_2m_mean,
      f.temperature_2m_p10,
      f.temperature_2m_p50,
      f.temperature_2m_p90,
      f.dewpoint_temperature_2m_mean,
      f.total_precipitation_1hr_mean,
      f.total_precipitation_1hr_p10,
      f.total_precipitation_1hr_p25,
      f.total_precipitation_1hr_p50,
      f.total_precipitation_1hr_p75,
      f.total_precipitation_1hr_p90,
      f.imerg_tp_1hr_mean,
      f.imerg_tp_1hr_p50,
      f.imerg_tp_1hr_p90,
      f.wind_speed_10m_mean,
      f.wind_speed_10m_p90,
      f.u_component_of_wind_10m_mean,
      f.v_component_of_wind_10m_mean,
      f.total_cloud_cover_mean,
      f.low_cloud_cover_mean,
      f.surface_solar_radiation_downwards_1hr_mean,
      f.total_sky_direct_solar_radiation_at_surface_1hr_mean,
      f.mean_sea_level_pressure_mean
    FROM UNNEST(t.forecast) AS f
    WHERE f.hours <= @horizonte_max_h
    ORDER BY f.hours
  ) AS serie
FROM `{tabela}` AS t
WHERE t.init_time IN UNNEST(@inits_utc)
  AND {filtro_espacial}
""".strip()


def listar_inits_principais(
    data_inicio: date = DATA_INICIO_RECORTE_A,
    data_fim: date = DATA_FIM_RECORTE_A,
    horas_utc: tuple[int, ...] = (0, 6, 12, 18),
) -> list[datetime]:
    """Gera a lista ordenada de rodadas no intervalo inclusivo."""
    saida: list[datetime] = []
    atual = data_inicio
    while atual <= data_fim:
        for h in horas_utc:
            saida.append(datetime(atual.year, atual.month, atual.day, h, 0, tzinfo=UTC))
        atual += timedelta(days=1)
    return saida


def executar_dry_run_weathernext_bq(
    data_inicio: date = DATA_INICIO_RECORTE_A,
    data_fim: date = DATA_FIM_RECORTE_A,
    horizonte_horas: int = HORIZONTE_ANALISE_HORAS,
    caminho_celulas: Path | None = None,
    horas_utc: tuple[int, ...] = (0, 6, 12, 18),
    cliente: ClienteBigQueryProtocolo | None = None,
) -> dict[str, object]:
    """Executa `dryRun=True` ($0,00) no BigQuery para medir o teto pré-clustering em GiB."""
    arq = caminho_celulas or (DIR_PARQUET_MALHA / "celulas_por_modelo" / "weathernext_3.parquet")
    df_cel = pl.read_parquet(arq)
    inits = listar_inits_principais(data_inicio, data_fim, horas_utc)

    cli = cliente or bigquery.Client(project=PROJETO_GCP_WEATHERNEXT)  # pragma: no cover
    wkt = _montar_wkt_multipoint(df_cel)
    resultados: dict[str, object] = {
        "projeto": PROJETO_GCP_WEATHERNEXT,
        "tabela": TABELA_BQ_WEATHERNEXT,
        "periodo": f"{data_inicio.isoformat()}..{data_fim.isoformat()}",
        "total_rodadas": len(inits),
        "total_celulas_0p1": df_cel.height,
        "horizonte_horas": horizonte_horas,
    }

    for rotulo, usar_bbox in (("multipoint_recorte_a", False), ("bbox_brasil", True)):
        sql = _montar_sql_weathernext(TABELA_BQ_WEATHERNEXT, wkt, usar_bbox_simples=usar_bbox)
        job_config = bigquery.QueryJobConfig(
            dry_run=True,
            use_query_cache=False,
            query_parameters=[
                bigquery.ArrayQueryParameter("inits_utc", "TIMESTAMP", inits),
                bigquery.ScalarQueryParameter("horizonte_max_h", "INT64", horizonte_horas),
            ],
        )
        job = cli.query(sql, job_config=job_config)
        bytes_proc = int(job.total_bytes_processed or 0)
        resultados[rotulo] = {
            "bytes_processados": bytes_proc,
            "gib_processados": round(bytes_proc / (1024**3), 2),
            "bytes_por_rodada_mb": round(bytes_proc / max(1, len(inits)) / (1024**2), 2),
        }

    return resultados
