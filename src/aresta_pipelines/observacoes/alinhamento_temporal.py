# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Contrato canônico de alinhamento temporal estrito em UTC para as observações do Aresta Climb.

Todas as séries observacionais são normalizadas para a convenção de início de intervalo `[t, t + Δt)`
em UTC estrito (`AT TIME ZONE 'UTC'`), reconciliando fontes que carimbam o fim do intervalo (`INMET`,
`CEMADEN`, `INPE MERGE`) com fontes que carimbam o início (`PARDIG-NRT`, `NASA IMERG Late`, `GOES-19 GLM`).
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl

FONTES_OBSERVACIONAIS: tuple[str, ...] = (
    "inmet",
    "cemaden",
    "inpe_merge",
    "pardig_nrt",
    "nasa_imerg_late",
    "goes19_glm",
)

_FONTES_FIM_HORA: frozenset[str] = frozenset({"inmet", "inpe_merge"})
_FONTES_INICIO_JANELA: frozenset[str] = frozenset({"pardig_nrt", "nasa_imerg_late", "goes19_glm"})


def normalizar_hora_canonica_utc(fonte: str, instante: datetime) -> datetime:
    """Converte um timestamp timezone-aware de `fonte` para a hora canônica `[H:00, H+1:00)` em UTC."""
    if instante.tzinfo is None:
        raise ValueError("Timestamp observacional precisa ser timezone-aware em UTC.")
    ts_utc = instante.astimezone(UTC)
    if fonte in _FONTES_FIM_HORA:
        base = ts_utc - timedelta(hours=1)
        return base.replace(minute=0, second=0, microsecond=0)
    if fonte == "cemaden":
        base = ts_utc - timedelta(seconds=1)
        return base.replace(minute=0, second=0, microsecond=0)
    if fonte in _FONTES_INICIO_JANELA:
        return ts_utc.replace(minute=0, second=0, microsecond=0)
    raise ValueError(f"Fonte observacional desconhecida: {fonte}")


def sql_hora_canonica_utc(fonte: str, coluna_ts: str) -> str:
    """Retorna a expressão DuckDB (UTC naive via `AT TIME ZONE 'UTC'`) para a hora canônica `[H, H+1)`."""
    if fonte in _FONTES_FIM_HORA:
        return f"DATE_TRUNC('hour', ({coluna_ts} AT TIME ZONE 'UTC') - INTERVAL 1 HOUR)"
    if fonte == "cemaden":
        return f"DATE_TRUNC('hour', ({coluna_ts} AT TIME ZONE 'UTC') - INTERVAL 1 SECOND)"
    if fonte in _FONTES_INICIO_JANELA:
        return f"DATE_TRUNC('hour', ({coluna_ts} AT TIME ZONE 'UTC'))"
    raise ValueError(f"Fonte observacional desconhecida: {fonte}")


def alinhar_tabela_horaria_duckdb(
    con: duckdb.DuckDBPyConnection,
    tabela: str,
    fonte: str,
    coluna_ts: str,
    coluna_chuva: str,
) -> pl.DataFrame:
    """Agrega `tabela` em hora canônica UTC independente do fuso configurado na sessão DuckDB."""
    expr_hora = sql_hora_canonica_utc(fonte, coluna_ts)
    query = f"""
        SELECT
            {expr_hora} AS hora_utc_naive,
            CAST(DATE_TRUNC('day', {expr_hora}) AS DATE) AS dia_utc,
            DATE_TRUNC('day', {expr_hora}) + INTERVAL (CAST(EXTRACT(HOUR FROM {expr_hora}) AS INTEGER) // 6 * 6) HOUR AS bloco_6h_naive,
            SUM({coluna_chuva}) AS chuva_mm
        FROM {tabela}
        GROUP BY 1, 2, 3
        ORDER BY 1
    """
    df = con.sql(query).pl()
    return df.with_columns(
        pl.col("hora_utc_naive").dt.replace_time_zone("UTC").alias("hora_utc"),
        pl.col("bloco_6h_naive").dt.replace_time_zone("UTC").alias("bloco_6h_utc"),
    ).select(["hora_utc", "dia_utc", "bloco_6h_utc", "chuva_mm"])


def escrever_parquet_atomico(df: pl.DataFrame, destino: Path) -> Path:
    """Grava `df` em Parquet comprimido com `zstd` via arquivo temporário e `os.replace` atômico."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(f"{destino.suffix}.tmp")
    df.write_parquet(temporario, compression="zstd")
    os.replace(temporario, destino)
    return destino


def construir_mascara_integridade_pardig(
    glob_parquets: str,
    inicio_utc: datetime,
    fim_utc: datetime,
) -> pl.DataFrame:
    """Constrói máscara horária explícita das lacunas (quadros ausentes/404) do PARDIG-NRT em UTC."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    inicio_naive = inicio_utc.astimezone(UTC).replace(tzinfo=None)
    fim_naive = fim_utc.astimezone(UTC).replace(tzinfo=None)
    glob_sql = glob_parquets.replace("\\", "/")
    expr_hora = sql_hora_canonica_utc("pardig_nrt", "quadro_utc")
    query = f"""
        WITH grade_horas AS (
            SELECT UNNEST(
                generate_series(
                    TIMESTAMP '{inicio_naive.isoformat(sep=" ")}',
                    TIMESTAMP '{fim_naive.isoformat(sep=" ")}' - INTERVAL 1 HOUR,
                    INTERVAL 1 HOUR
                )
            ) AS hora_utc_naive
        ),
        quadros_ok AS (
            SELECT DISTINCT
                {expr_hora} AS hora_utc_naive,
                (quadro_utc AT TIME ZONE 'UTC') AS quadro_naive
            FROM read_parquet('{glob_sql}', hive_partitioning=true)
            WHERE status = 'ok'
        ),
        contagem AS (
            SELECT hora_utc_naive, CAST(COUNT(*) AS INTEGER) AS quadros_validos
            FROM quadros_ok
            GROUP BY 1
        )
        SELECT
            g.hora_utc_naive,
            COALESCE(c.quadros_validos, 0) AS quadros_validos,
            (COALESCE(c.quadros_validos, 0) = 4) AS hora_integra
        FROM grade_horas g
        LEFT JOIN contagem c USING (hora_utc_naive)
        ORDER BY 1
    """
    df = con.sql(query).pl()
    return df.with_columns(
        pl.col("hora_utc_naive").dt.replace_time_zone("UTC").alias("hora_utc")
    ).select(["hora_utc", "quadros_validos", "hora_integra"])
