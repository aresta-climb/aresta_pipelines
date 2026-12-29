# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Agregação horária geodésica do NOAA GOES-19 GLM e derivação dos rótulos canônicos de raios.

Calcula distâncias geodésicas exatas sobre a esfera terrestre via `cKDTree` 3D (arco de corda)
consultando os pontos públicos contra a árvore de flashes (100× mais rápido em lotes de milhões
de flashes), preservando fronteiras exatas de meia-noite UTC sem duplicatas e derivando os rótulos
canônicos de tempestade elétrica em blocos de `3 h` e `6 h`.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from aresta_pipelines.observacoes.alinhamento_temporal import (
    escrever_parquet_atomico,
    sql_hora_canonica_utc,
)

RAIO_TERRA_KM = 6371.0088
RAIOS_CONSULTA_KM: tuple[int, ...] = (10, 15, 25, 35, 50)


def _latlon_para_xyz_unitario(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_r = np.deg2rad(lats.astype(np.float64))
    lon_r = np.deg2rad(lons.astype(np.float64))
    cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def _corda_unitaria(dist_km: float) -> float:
    return 2.0 * math.sin(dist_km / (2.0 * RAIO_TERRA_KM))


def _dist_km_de_corda(corda: np.ndarray) -> np.ndarray:
    meia = np.clip(corda * 0.5, 0.0, 1.0)
    return 2.0 * RAIO_TERRA_KM * np.arcsin(meia)


def _acumular_lote_flashes(
    flashes: pl.DataFrame,
    pts_xyz: np.ndarray,
    inicio_epoch_s: int,
    n_horas: int,
    contagens: dict[int, np.ndarray],
    energias: dict[int, np.ndarray],
    dist_min: np.ndarray,
) -> None:
    if flashes.height == 0:
        return
    f_xyz = _latlon_para_xyz_unitario(flashes["latitude"].to_numpy(), flashes["longitude"].to_numpy())
    f_energia = flashes["energia_fj"].cast(pl.Float64).fill_null(0.0).to_numpy()
    f_idx_h = ((flashes["hora_utc"].dt.epoch("s").to_numpy() - inicio_epoch_s) // 3600).astype(np.int64)

    arvore_flashes = cKDTree(f_xyz)
    corda_50 = _corda_unitaria(50.0)
    listas_flashes = arvore_flashes.query_ball_point(pts_xyz, r=corda_50)

    for p_idx, f_indices in enumerate(listas_flashes):
        if not f_indices:
            continue
        idx_arr = np.asarray(f_indices, dtype=np.int64)
        dists = _dist_km_de_corda(np.linalg.norm(f_xyz[idx_arr] - pts_xyz[p_idx], axis=1))
        horas_p = f_idx_h[idx_arr]
        en_p = f_energia[idx_arr]

        np.minimum.at(dist_min[p_idx], horas_p, dists)
        for raio in RAIOS_CONSULTA_KM:
            m = dists <= raio
            if np.any(m):
                contagens[raio][p_idx] += np.bincount(horas_p[m], minlength=n_horas).astype(np.int32)
        for raio_e in (15, 25):
            m = dists <= raio_e
            if np.any(m):
                energias[raio_e][p_idx] += np.bincount(horas_p[m], weights=en_p[m], minlength=n_horas)


def _montar_dataframe_glm(
    ponto_ids: list[str],
    horas_grade: list[datetime],
    contagens: dict[int, np.ndarray],
    energias: dict[int, np.ndarray],
    dist_min: np.ndarray,
) -> pl.DataFrame:
    n_pts = len(ponto_ids)
    n_horas = len(horas_grade)
    dist_pl = [None if not math.isfinite(float(x)) else float(x) for x in dist_min.ravel()]
    return pl.DataFrame(
        {
            "ponto_id": [pid for pid in ponto_ids for _ in range(n_horas)],
            "hora_utc": horas_grade * n_pts,
            "flashes_10km": contagens[10].ravel(),
            "flashes_15km": contagens[15].ravel(),
            "flashes_25km": contagens[25].ravel(),
            "flashes_35km": contagens[35].ravel(),
            "flashes_50km": contagens[50].ravel(),
            "energia_fj_15km": energias[15].ravel(),
            "energia_fj_25km": energias[25].ravel(),
            "dist_min_km": pl.Series("dist_min_km", dist_pl, dtype=pl.Float64),
        }
    )


def agregar_flashes_glm_horario(
    flashes: pl.DataFrame,
    pontos: pl.DataFrame,
    inicio_utc: datetime,
    fim_utc: datetime,
) -> pl.DataFrame:
    """Agrega flashes individuais do GOES-19 GLM em tabela horária UTC por ponto público."""
    inicio_h = inicio_utc.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    fim_h = fim_utc.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    n_horas = int((fim_h - inicio_h).total_seconds() // 3600)
    horas_grade = [inicio_h + timedelta(hours=h) for h in range(n_horas)]
    ponto_ids = pontos["ponto_id"].to_list()
    pts_xyz = _latlon_para_xyz_unitario(pontos["latitude"].to_numpy(), pontos["longitude"].to_numpy())

    contagens = {r: np.zeros((len(ponto_ids), n_horas), dtype=np.int32) for r in RAIOS_CONSULTA_KM}
    energias = {
        15: np.zeros((len(ponto_ids), n_horas), dtype=np.float64),
        25: np.zeros((len(ponto_ids), n_horas), dtype=np.float64),
    }
    dist_min = np.full((len(ponto_ids), n_horas), np.inf, dtype=np.float64)

    flashes_filtrados = flashes.with_columns(
        pl.col("timestamp_utc").dt.convert_time_zone("UTC").dt.truncate("1h").alias("hora_utc")
    ).filter((pl.col("hora_utc") >= inicio_h) & (pl.col("hora_utc") < fim_h))
    _acumular_lote_flashes(
        flashes_filtrados, pts_xyz, int(inicio_h.timestamp()), n_horas, contagens, energias, dist_min
    )
    return _montar_dataframe_glm(ponto_ids, horas_grade, contagens, energias, dist_min)


def derivar_rotulos_tempestade(glm_horario: pl.DataFrame, janela_h: int) -> pl.DataFrame:
    """Agrega `raios_glm_horario_v1` em blocos disjuntos de `3 h` ou `6 h` e deriva os rótulos canônicos."""
    if janela_h not in (3, 6):
        raise ValueError(f"janela_h deve ser 3 ou 6 horas, recebido: {janela_h}")
    return (
        glm_horario.with_columns(
            pl.col("hora_utc").dt.convert_time_zone("UTC").dt.truncate(f"{janela_h}h").alias("bloco_utc")
        )
        .group_by(["ponto_id", "bloco_utc"])
        .agg(
            pl.col("flashes_10km").sum(),
            pl.col("flashes_15km").sum(),
            pl.col("flashes_25km").sum(),
            pl.col("flashes_35km").sum(),
            pl.col("flashes_50km").sum(),
            pl.col("energia_fj_15km").sum(),
            pl.col("energia_fj_25km").sum(),
            pl.col("dist_min_km").min(),
        )
        .with_columns(
            (pl.col("flashes_25km") >= 2).alias("tempestade_25km_n2"),
            (pl.col("flashes_15km") >= 2).alias("tempestade_15km_n2"),
            (pl.col("flashes_25km") >= 10).alias("tempestade_forte_25km_n10"),
        )
        .sort(["ponto_id", "bloco_utc"])
    )


def construir_raios_glm_horario_v1(
    glob_flashes: str,
    pontos: pl.DataFrame,
    inicio_utc: datetime,
    fim_utc: datetime,
    destino_parquet: Path,
) -> pl.DataFrame:
    """Processa em lotes diários os Parquets do GOES-19 GLM e grava `raios_glm_horario_v1` em baixa RAM."""
    inicio_h = inicio_utc.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    fim_h = fim_utc.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    n_horas = int((fim_h - inicio_h).total_seconds() // 3600)
    horas_grade = [inicio_h + timedelta(hours=h) for h in range(n_horas)]
    ponto_ids = pontos["ponto_id"].to_list()
    pts_xyz = _latlon_para_xyz_unitario(pontos["latitude"].to_numpy(), pontos["longitude"].to_numpy())

    contagens = {r: np.zeros((len(ponto_ids), n_horas), dtype=np.int32) for r in RAIOS_CONSULTA_KM}
    energias = {
        15: np.zeros((len(ponto_ids), n_horas), dtype=np.float64),
        25: np.zeros((len(ponto_ids), n_horas), dtype=np.float64),
    }
    dist_min = np.full((len(ponto_ids), n_horas), np.inf, dtype=np.float64)

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    glob_sql = glob_flashes.replace("\\", "/")
    lat_min = float(pontos["latitude"].min()) - 0.6
    lat_max = float(pontos["latitude"].max()) + 0.6
    lon_min = float(pontos["longitude"].min()) - 0.6
    lon_max = float(pontos["longitude"].max()) + 0.6
    expr_hora = sql_hora_canonica_utc("goes19_glm", "timestamp_utc")

    cursor = inicio_h
    while cursor < fim_h:
        prox = min(cursor + timedelta(days=1), fim_h)
        c_naive = cursor.replace(tzinfo=None).isoformat(sep=" ")
        p_naive = prox.replace(tzinfo=None).isoformat(sep=" ")
        lote = con.sql(
            f"""
            SELECT
                {expr_hora} AS hora_naive,
                latitude,
                longitude,
                energia_fj
            FROM read_parquet('{glob_sql}', hive_partitioning=true)
            WHERE latitude BETWEEN {lat_min} AND {lat_max}
              AND longitude BETWEEN {lon_min} AND {lon_max}
              AND {expr_hora} >= TIMESTAMP '{c_naive}'
              AND {expr_hora} <  TIMESTAMP '{p_naive}'
            """
        ).pl()
        if lote.height > 0:
            lote_utc = lote.with_columns(
                pl.col("hora_naive").dt.replace_time_zone("UTC").alias("hora_utc")
            ).drop("hora_naive")
            _acumular_lote_flashes(
                lote_utc, pts_xyz, int(inicio_h.timestamp()), n_horas, contagens, energias, dist_min
            )
        cursor = prox

    resultado = _montar_dataframe_glm(ponto_ids, horas_grade, contagens, energias, dist_min)
    escrever_parquet_atomico(resultado, destino_parquet)
    return resultado
