# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Controle de qualidade simétrico (janela móvel de 31 dias) para pluviômetros INMET e CEMADEN.

Aplica limites físicos (`< 0 mm`, `> 50 mm/10 min`, `> 120 mm/h`, `> 300 mm/24 h`), completude diária
e subdiária (`>= 22 h` INMET, `>= 20 h` CEMADEN, `>= 5 h` em blocos `6 h`) e a regra simétrica em
janela móvel centrada de 31 dias (`±15 d`) contra o consenso satelital independente
`0,5 × PARDIG-NRT + 0,5 × NASA IMERG Late` (`max(S_sat, S_est) >= 50 mm`, faixa `[0,40; 2,50]`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from aresta_pipelines.observacoes.alinhamento_temporal import (
    escrever_parquet_atomico,
    sql_hora_canonica_utc,
)

JANELA_MOVEL_MEIA_DIAS = 15
LIMIAR_SOMA_31D_MM = 50.0
RAZAO_MINIMA_31D = 0.40
RAZAO_MAXIMA_31D = 2.50
LIMITE_FISICO_10M_MM = 50.0
LIMITE_FISICO_1H_MM = 120.0
LIMITE_FISICO_24H_MM = 300.0
MIN_HORAS_INMET_DIA = 22
MIN_HORAS_CEMADEN_DIA = 20
MIN_HORAS_BLOCO_6H = 5


def _avaliar_estacao_31d(df_est: pl.DataFrame) -> pl.DataFrame:
    df_ord = df_est.sort("dia_utc")
    n = df_ord.height
    origens = df_ord["origem_rede"].to_list()
    dias_ord = np.array([d.toordinal() for d in df_ord["dia_utc"].to_list()], dtype=np.int64)
    chuvas = df_ord["chuva_mm"].cast(pl.Float64).to_numpy()
    horas = df_ord["horas_validas"].cast(pl.Int64).to_numpy()
    flags_fis = df_ord["flag_extremo_fisico"].to_numpy()
    sats = df_ord["sat_consenso_mm"].cast(pl.Float64).fill_null(0.0).to_numpy()

    min_horas = np.array(
        [MIN_HORAS_INMET_DIA if o == "inmet" else MIN_HORAS_CEMADEN_DIA for o in origens],
        dtype=np.int64,
    )
    fis_invalido = flags_fis | (chuvas < 0.0) | (chuvas > LIMITE_FISICO_24H_MM)
    comp_invalida = (~fis_invalido) & (horas < min_horas)
    elegivel = (~fis_invalido) & (~comp_invalida)

    qc_aprovado = np.zeros(n, dtype=bool)
    qc_motivo: list[str] = [""] * n
    est_31d = np.zeros(n, dtype=np.float64)
    sat_31d = np.zeros(n, dtype=np.float64)
    razao_31d: list[float | None] = [None] * n

    for i in range(n):
        if fis_invalido[i]:
            qc_motivo[i] = "extremo_fisico"
            continue
        if comp_invalida[i]:
            qc_motivo[i] = "completude_insuficiente"
            continue
        mascara_j = elegivel & (np.abs(dias_ord - dias_ord[i]) <= JANELA_MOVEL_MEIA_DIAS)
        s_est = float(np.sum(chuvas[mascara_j]))
        s_sat = float(np.sum(sats[mascara_j]))
        est_31d[i] = s_est
        sat_31d[i] = s_sat
        razao_31d[i] = (s_est / s_sat) if s_sat > 0.0 else None

        if max(s_sat, s_est) < LIMIAR_SOMA_31D_MM:
            qc_aprovado[i] = True
            qc_motivo[i] = "aprovado_janela_seca"
        elif s_sat >= LIMIAR_SOMA_31D_MM and s_est < RAZAO_MINIMA_31D * s_sat:
            qc_motivo[i] = "submedicao_31d"
        elif s_est >= LIMIAR_SOMA_31D_MM and s_est > RAZAO_MAXIMA_31D * s_sat:
            qc_motivo[i] = "supermedicao_31d"
        else:
            qc_aprovado[i] = True
            qc_motivo[i] = "aprovado"

    return df_ord.with_columns(
        pl.Series("qc_aprovado", qc_aprovado, dtype=pl.Boolean),
        pl.Series("qc_motivo", qc_motivo, dtype=pl.String),
        pl.Series("razao_sat_31d", razao_31d, dtype=pl.Float64),
        pl.Series("sat_31d_mm", sat_31d, dtype=pl.Float64),
        pl.Series("est_31d_mm", est_31d, dtype=pl.Float64),
    )


def avaliar_qc_pluviometros_diario(
    diario_estacoes: pl.DataFrame,
    consenso_satelite_diario: pl.DataFrame,
) -> pl.DataFrame:
    """Aplica o QC v1 simétrico diário unindo `diario_estacoes` ao consenso `0,5 PARDIG + 0,5 IMERG`."""
    sat = consenso_satelite_diario.with_columns(
        (0.5 * pl.col("sat_pardig_mm").fill_null(0.0) + 0.5 * pl.col("sat_imerg_mm").fill_null(0.0)).alias(
            "sat_consenso_mm"
        )
    ).select(["estacao_id", "dia_utc", "sat_pardig_mm", "sat_imerg_mm", "sat_consenso_mm"])

    combinado = diario_estacoes.join(sat, on=["estacao_id", "dia_utc"], how="left").with_columns(
        pl.col("sat_consenso_mm").fill_null(0.0)
    )
    partes = [
        _avaliar_estacao_31d(grupo)
        for _, grupo in combinado.group_by("estacao_id", maintain_order=True)
    ]
    return pl.concat(partes).sort(["estacao_id", "dia_utc"])


def agregar_blocos_6h_limpos(horario_limpo: pl.DataFrame) -> pl.DataFrame:
    """Agrega observações horárias aprovadas em blocos disjuntos de `6 h` exigindo `>= 5` horas válidas."""
    return (
        horario_limpo.filter(pl.col("qc_aprovado"))
        .with_columns(
            pl.col("hora_utc").dt.convert_time_zone("UTC").dt.truncate("6h").alias("bloco_6h_utc")
        )
        .group_by(["estacao_id", "origem_rede", "bloco_6h_utc"])
        .agg(
            pl.col("chuva_mm").sum().alias("chuva_mm"),
            pl.len().cast(pl.Int32).alias("horas_validas"),
        )
        .filter(pl.col("horas_validas") >= MIN_HORAS_BLOCO_6H)
        .sort(["estacao_id", "bloco_6h_utc"])
    )


def consolidar_combinado_pontual_v1(
    inmet_limpo: pl.DataFrame,
    cemaden_limpo: pl.DataFrame,
) -> pl.DataFrame:
    """Consolida `inmet_limpo_v1` (Tier A) e `cemaden_limpo_v1` (Tier B) em `combinado_pontual_v1`."""
    return pl.concat([inmet_limpo, cemaden_limpo], how="diagonal_relaxed")


def executar_qc_pluviometros_em_disco(
    dir_observacoes: Path,
    caminho_pontos: Path,
    dir_saida: Path,
    inicio_utc: datetime,
    fim_utc: datetime,
) -> dict[str, int]:
    """Executa o QC v1 diretamente nos Parquets brutos e grava `inmet_limpo_v1`, `cemaden_limpo_v1` e `combinado_pontual_v1`."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    base_obs = str(dir_observacoes).replace("\\", "/")
    arq_pontos = str(caminho_pontos).replace("\\", "/")
    ini_s = inicio_utc.astimezone(UTC).replace(tzinfo=None).isoformat(sep=" ")
    fim_s = fim_utc.astimezone(UTC).replace(tzinfo=None).isoformat(sep=" ")

    expr_inmet = sql_hora_canonica_utc("inmet", "i.timestamp_utc")
    expr_cem = sql_hora_canonica_utc("cemaden", "c.timestamp_utc")
    expr_pardig = sql_hora_canonica_utc("pardig_nrt", "p.quadro_utc")
    expr_imerg = sql_hora_canonica_utc("nasa_imerg_late", "m.quadro_utc")

    con.execute(
        f"""
        CREATE TABLE estacoes AS
        SELECT
            'inmet:' || codigo_origem AS estacao_id,
            'inmet' AS origem_rede,
            uf,
            latitude,
            longitude,
            CAST(ROUND((latitude + 90.0) * 10.0) AS INTEGER) AS idx_lat_pardig,
            CAST(ROUND(((longitude + 360.0) % 360.0) * 10.0) AS INTEGER) AS idx_lon_pardig,
            CAST(FLOOR(latitude * 10.0) AS INTEGER) AS cell_lat_010,
            CAST(FLOOR(longitude * 10.0) AS INTEGER) AS cell_lon_010
        FROM read_parquet('{arq_pontos}')
        WHERE origem = 'inmet'
        UNION ALL
        SELECT
            'cemaden:' || cod_estacao AS estacao_id,
            'cemaden' AS origem_rede,
            MIN(uf) AS uf,
            MEDIAN(latitude) AS latitude,
            MEDIAN(longitude) AS longitude,
            CAST(ROUND((MEDIAN(latitude) + 90.0) * 10.0) AS INTEGER) AS idx_lat_pardig,
            CAST(ROUND(((MEDIAN(longitude) + 360.0) % 360.0) * 10.0) AS INTEGER) AS idx_lon_pardig,
            CAST(FLOOR(MEDIAN(latitude) * 10.0) AS INTEGER) AS cell_lat_010,
            CAST(FLOOR(MEDIAN(longitude) * 10.0) AS INTEGER) AS cell_lon_010
        FROM read_parquet('{base_obs}/cemaden/**/dados.parquet', hive_partitioning=true)
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
        GROUP BY cod_estacao
        """
    )

    horario_bruto = con.sql(
        f"""
        WITH inmet_h AS (
            SELECT
                'inmet:' || i.codigo_inmet AS estacao_id,
                'inmet' AS origem_rede,
                {expr_inmet} AS hora_naive,
                CAST(i.chuva_mm AS DOUBLE) AS chuva_mm,
                (i.chuva_mm < 0.0 OR i.chuva_mm > {LIMITE_FISICO_1H_MM}) AS flag_extremo_h
            FROM read_parquet('{base_obs}/inmet/**/dados.parquet', hive_partitioning=true) i
            SEMI JOIN estacoes e ON ('inmet:' || i.codigo_inmet) = e.estacao_id
            WHERE i.chuva_mm IS NOT NULL
              AND {expr_inmet} >= TIMESTAMP '{ini_s}'
              AND {expr_inmet} <  TIMESTAMP '{fim_s}'
        ),
        cemaden_h AS (
            SELECT
                'cemaden:' || c.cod_estacao AS estacao_id,
                'cemaden' AS origem_rede,
                {expr_cem} AS hora_naive,
                SUM(CASE WHEN c.chuva_mm >= 0.0 AND c.chuva_mm <= {LIMITE_FISICO_10M_MM} THEN c.chuva_mm ELSE 0.0 END) AS chuva_mm,
                (
                    BOOL_OR(c.chuva_mm < 0.0 OR c.chuva_mm > {LIMITE_FISICO_10M_MM})
                    OR SUM(CASE WHEN c.chuva_mm >= 0.0 AND c.chuva_mm <= {LIMITE_FISICO_10M_MM} THEN c.chuva_mm ELSE 0.0 END) > {LIMITE_FISICO_1H_MM}
                ) AS flag_extremo_h
            FROM read_parquet('{base_obs}/cemaden/**/dados.parquet', hive_partitioning=true) c
            SEMI JOIN estacoes e ON ('cemaden:' || c.cod_estacao) = e.estacao_id
            WHERE c.chuva_mm IS NOT NULL
              AND {expr_cem} >= TIMESTAMP '{ini_s}'
              AND {expr_cem} <  TIMESTAMP '{fim_s}'
            GROUP BY 1, 2, 3
        )
        SELECT * FROM inmet_h
        UNION ALL
        SELECT * FROM cemaden_h
        """
    ).pl()

    diario_bruto = (
        horario_bruto.with_columns(pl.col("hora_naive").dt.date().alias("dia_utc"))
        .group_by(["estacao_id", "origem_rede", "dia_utc"])
        .agg(
            pl.col("chuva_mm").sum().alias("chuva_mm"),
            pl.len().cast(pl.Int32).alias("horas_validas"),
            pl.col("flag_extremo_h").any().alias("flag_extremo_fisico"),
        )
    )

    sat_diario = con.sql(
        f"""
        WITH pardig_d AS (
            SELECT
                e.estacao_id,
                CAST(DATE_TRUNC('day', {expr_pardig}) AS DATE) AS dia_utc,
                SUM(p.chuva_mm) AS sat_pardig_mm
            FROM read_parquet('{base_obs}/pardig_nrt/**/dados.parquet', hive_partitioning=true) p
            JOIN estacoes e
              ON CAST(p.idx_lat AS INTEGER) = e.idx_lat_pardig
             AND CAST(p.idx_lon AS INTEGER) = e.idx_lon_pardig
            WHERE {expr_pardig} >= TIMESTAMP '{ini_s}'
              AND {expr_pardig} <  TIMESTAMP '{fim_s}'
            GROUP BY 1, 2
        ),
        imerg_d AS (
            SELECT
                e.estacao_id,
                CAST(DATE_TRUNC('day', {expr_imerg}) AS DATE) AS dia_utc,
                SUM(m.chuva_mm) AS sat_imerg_mm
            FROM read_parquet('{base_obs}/nasa_imerg_late/**/dados.parquet', hive_partitioning=true) m
            JOIN estacoes e
              ON CAST(ROUND(m.latitude * 10.0 - 0.5) AS INTEGER) = e.cell_lat_010
             AND CAST(ROUND(m.longitude * 10.0 - 0.5) AS INTEGER) = e.cell_lon_010
            WHERE {expr_imerg} >= TIMESTAMP '{ini_s}'
              AND {expr_imerg} <  TIMESTAMP '{fim_s}'
            GROUP BY 1, 2
        )
        SELECT
            COALESCE(p.estacao_id, m.estacao_id) AS estacao_id,
            COALESCE(p.dia_utc, m.dia_utc) AS dia_utc,
            COALESCE(p.sat_pardig_mm, 0.0) AS sat_pardig_mm,
            COALESCE(m.sat_imerg_mm, 0.0) AS sat_imerg_mm
        FROM pardig_d p
        FULL OUTER JOIN imerg_d m USING (estacao_id, dia_utc)
        """
    ).pl()

    meta_est = con.sql("SELECT estacao_id, uf, latitude, longitude FROM estacoes").pl()
    diario_qc = avaliar_qc_pluviometros_diario(diario_bruto, sat_diario).join(
        meta_est, on="estacao_id", how="left"
    )

    horario_qc = (
        horario_bruto.with_columns(
            pl.col("hora_naive").dt.replace_time_zone("UTC").alias("hora_utc"),
            pl.col("hora_naive").dt.date().alias("dia_utc"),
        )
        .join(
            diario_qc.select(["estacao_id", "dia_utc", "qc_aprovado", "qc_motivo", "uf", "latitude", "longitude"]),
            on=["estacao_id", "dia_utc"],
            how="left",
        )
        .drop("hora_naive")
    )

    inmet_d = diario_qc.filter(pl.col("origem_rede") == "inmet")
    cemaden_d = diario_qc.filter(pl.col("origem_rede") == "cemaden")
    combinado_d = consolidar_combinado_pontual_v1(inmet_d, cemaden_d)

    inmet_h = horario_qc.filter(pl.col("origem_rede") == "inmet")
    cemaden_h = horario_qc.filter(pl.col("origem_rede") == "cemaden")
    combinado_h = consolidar_combinado_pontual_v1(inmet_h, cemaden_h)
    combinado_6h = agregar_blocos_6h_limpos(combinado_h).join(meta_est, on="estacao_id", how="left")

    escrever_parquet_atomico(inmet_d, dir_saida / "inmet_limpo_v1" / "chuva_diario.parquet")
    escrever_parquet_atomico(inmet_h, dir_saida / "inmet_limpo_v1" / "chuva_horario.parquet")
    escrever_parquet_atomico(cemaden_d, dir_saida / "cemaden_limpo_v1" / "chuva_diario.parquet")
    escrever_parquet_atomico(cemaden_h, dir_saida / "cemaden_limpo_v1" / "chuva_horario.parquet")
    escrever_parquet_atomico(combinado_d, dir_saida / "combinado_pontual_v1" / "chuva_diario.parquet")
    escrever_parquet_atomico(combinado_6h, dir_saida / "combinado_pontual_v1" / "chuva_6h.parquet")
    escrever_parquet_atomico(combinado_h, dir_saida / "combinado_pontual_v1" / "chuva_horario.parquet")

    return {
        "inmet_dias_total": inmet_d.height,
        "inmet_dias_aprovados": int(inmet_d.filter(pl.col("qc_aprovado")).height),
        "cemaden_dias_total": cemaden_d.height,
        "cemaden_dias_aprovados": int(cemaden_d.filter(pl.col("qc_aprovado")).height),
        "combinado_blocos_6h": combinado_6h.height,
    }
