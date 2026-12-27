# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor assíncrono do Google DeepMind PARDIG-NRT (`0,10°`, 15 min, recorte Brasil inteiro).

Armazena em formato esparso comprimido (`zstd`): somente células com `chuva_mm > 0` no recorte
`lat -34..+5.5`, `lon -74..-34.5`, acompanhadas de `quadros.parquet` com o catálogo exato dos
quadros de 15 min presentes (distinguindo zero físico real de lacuna 404).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import zstandard as zstd

from aresta_pipelines.configuracao import (
    BBOX_BRASIL_PARDIG,
    DIR_PARQUET_OBSERVACOES,
    URL_PARDIG_NRT_BASE,
)

PARDIG_TOTAL_LATS = 1801
PARDIG_TOTAL_LONS = 3600
PARDIG_TOTAL_BYTES = PARDIG_TOTAL_LATS * PARDIG_TOTAL_LONS * 4
FATOR_MH_PARA_MM_15M = 250.0  # 1 m/h * 0.25 h * 1000 mm/m

# Índices exatos do recorte Brasil no grid 0,10° (lat -90..+90, lon 0..359.9)
IDX_LAT_MIN = int(round((BBOX_BRASIL_PARDIG["lat_min"] + 90.0) * 10.0))  # 560 (-34.0)
IDX_LAT_MAX = int(round((BBOX_BRASIL_PARDIG["lat_max"] + 90.0) * 10.0))  # 955 (+5.5)
IDX_LON_MIN = int(round(((BBOX_BRASIL_PARDIG["lon_min"] % 360.0)) * 10.0))  # 2860 (-74.0)
IDX_LON_MAX = int(round(((BBOX_BRASIL_PARDIG["lon_max"] % 360.0)) * 10.0))  # 3255 (-34.5)


def _formatar_carimbo(ts: datetime) -> str:
    return ts.strftime("%Y%m%dT%H%M%S")


async def _baixar_quadro(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    ts: datetime,
    url_base: str,
) -> tuple[datetime, str, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    carimbo = _formatar_carimbo(ts)
    url = f"{url_base}/{carimbo}/predictions.zarr/precipitation/c/0/0"
    async with semaforo:
        for tentativa in range(3):
            try:
                resp = await cliente.get(url)
                if resp.status_code == 404:
                    return ts, "ausente_404", None, None, None
                if resp.status_code in (429, 500, 502, 503, 504) and tentativa < 2:
                    await asyncio.sleep(0.5 * (tentativa + 1))
                    continue
                resp.raise_for_status()
                bruto = zstd.ZstdDecompressor().decompress(resp.content)
                if len(bruto) != PARDIG_TOTAL_BYTES:
                    return ts, f"tamanho_invalido_{len(bruto)}", None, None, None
                grade = np.frombuffer(bruto, dtype="<f4").reshape(
                    PARDIG_TOTAL_LATS, PARDIG_TOTAL_LONS
                )
                sub = grade[IDX_LAT_MIN : IDX_LAT_MAX + 1, IDX_LON_MIN : IDX_LON_MAX + 1]
                mm = sub * FATOR_MH_PARA_MM_15M
                mascara = np.isfinite(mm) & (mm > 0.0)
                rel_y, rel_x = np.nonzero(mascara)
                if rel_y.size == 0:
                    return (
                        ts,
                        "ok",
                        np.empty(0, dtype=np.int16),
                        np.empty(0, dtype=np.int16),
                        np.empty(0, dtype=np.float32),
                    )
                return (
                    ts,
                    "ok",
                    (rel_y + IDX_LAT_MIN).astype(np.int16),
                    (rel_x + IDX_LON_MIN).astype(np.int16),
                    mm[rel_y, rel_x].astype(np.float32),
                )
            except httpx.HTTPError:
                if tentativa == 2:
                    return ts, "erro_http", None, None, None
                await asyncio.sleep(0.5 * (tentativa + 1))
    return ts, "erro_http", None, None, None


async def coletar_dia_pardig_nrt(
    dia: date,
    dir_saida: Path | None = None,
    concorrencia: int = 16,
    sobrescrever: bool = False,
    url_base: str = URL_PARDIG_NRT_BASE,
) -> dict[str, object]:
    """Baixa todos os 96 quadros de 15 min de `dia` (Brasil inteiro) e grava em Parquet (`zstd`)."""
    base = dir_saida or (DIR_PARQUET_OBSERVACOES / "pardig_nrt")
    pasta = base / f"ano={dia.year:04d}" / f"mes={dia.month:02d}" / f"dia={dia.day:02d}"
    arq_dados = pasta / "dados.parquet"
    arq_quadros = pasta / "quadros.parquet"

    if not sobrescrever and arq_dados.exists() and arq_quadros.exists():
        return {
            "dia": dia.isoformat(),
            "status": "ja_existente",
            "tamanho_bytes": arq_dados.stat().st_size + arq_quadros.stat().st_size,
        }

    inicio = datetime(dia.year, dia.month, dia.day, 0, 0, tzinfo=UTC)
    instantes = [inicio + timedelta(minutes=15 * i) for i in range(96)]

    semaforo = asyncio.Semaphore(concorrencia)
    limites = httpx.Limits(max_connections=concorrencia + 4, max_keepalive_connections=concorrencia)
    async with httpx.AsyncClient(timeout=30.0, limits=limites) as cliente:
        resultados = await asyncio.gather(
            *(_baixar_quadro(cliente, semaforo, ts, url_base.rstrip("/")) for ts in instantes)
        )

    ts_list: list[datetime] = []
    status_list: list[str] = []
    n_pos_list: list[int] = []

    col_ts: list[np.ndarray] = []
    col_y: list[np.ndarray] = []
    col_x: list[np.ndarray] = []
    col_mm: list[np.ndarray] = []

    for ts, st, ys, xs, mms in resultados:
        ts_list.append(ts)
        status_list.append(st)
        n_pos = int(ys.size) if ys is not None else 0
        n_pos_list.append(n_pos)
        if st == "ok" and n_pos > 0:
            us = int(ts.timestamp() * 1_000_000)
            col_ts.append(np.full(n_pos, us, dtype=np.int64))
            col_y.append(ys)
            col_x.append(xs)
            col_mm.append(mms)

    pasta.mkdir(parents=True, exist_ok=True)
    df_quadros = pl.DataFrame(
        {
            "quadro_utc": ts_list,
            "status": status_list,
            "celulas_com_chuva": n_pos_list,
        },
        schema={
            "quadro_utc": pl.Datetime("us", "UTC"),
            "status": pl.String,
            "celulas_com_chuva": pl.Int32,
        },
    )

    if col_ts:
        df_dados = pl.DataFrame(
            {
                "quadro_utc": pl.Series(np.concatenate(col_ts)).cast(pl.Datetime("us", "UTC")),
                "idx_lat": pl.Series(np.concatenate(col_y), dtype=pl.Int16),
                "idx_lon": pl.Series(np.concatenate(col_x), dtype=pl.Int16),
                "chuva_mm": pl.Series(np.concatenate(col_mm), dtype=pl.Float32),
            }
        )
    else:
        df_dados = pl.DataFrame(
            schema={
                "quadro_utc": pl.Datetime("us", "UTC"),
                "idx_lat": pl.Int16,
                "idx_lon": pl.Int16,
                "chuva_mm": pl.Float32,
            }
        )

    tmp_q = pasta / "quadros.parquet.tmp"
    tmp_d = pasta / "dados.parquet.tmp"
    df_quadros.write_parquet(tmp_q, compression="zstd")
    df_dados.write_parquet(tmp_d, compression="zstd", compression_level=6)
    tmp_q.replace(arq_quadros)
    tmp_d.replace(arq_dados)

    quadros_ok = sum(1 for s in status_list if s == "ok")
    return {
        "dia": dia.isoformat(),
        "status": "ok",
        "quadros_ok": quadros_ok,
        "quadros_ausentes": 96 - quadros_ok,
        "linhas_positivas": df_dados.height,
        "tamanho_bytes": arq_dados.stat().st_size + arq_quadros.stat().st_size,
    }
