# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor assíncrono de raios reais observados pelo satélite NOAA GOES-19 GLM (`s3://noaa-goes19`).

Lê os arquivos NetCDF4/HDF5 (`GLM-L2-LCFA`, 20 s) diretamente em memória via `h5py` sem gravar
arquivos brutos em disco, desempacota corretamente os inteiros `int16` com `_Unsigned='true'`,
filtra flashes válidos (`flash_quality_flag == 0`) dentro do Brasil e grava dois Parquets (`zstd`)
por dia:
- `flashes.parquet`: catálogo completo de cada raio individual (`timestamp_utc`, `latitude`,
  `longitude`, `energia_fj`, `area_km2`) para consultas de distância exata aos picos e estações;
- `grade_horaria.parquet`: densidade horária agregada na mesma grade `0,10°` do WeatherNext 3 e
  do PARDIG-NRT para cruzamento imediato no DuckDB.
"""

from __future__ import annotations

import asyncio
import io
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime
from pathlib import Path

import h5py
import httpx
import numpy as np
import polars as pl

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.configuracao import (
    BBOX_BRASIL_PARDIG,
    DIR_PARQUET_OBSERVACOES,
    URL_GOES19_S3,
)

_NS_S3 = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_EPOCA_J2000_S = int(datetime(2000, 1, 1, 12, 0, 0, tzinfo=UTC).timestamp())
_FILL_U16 = 65_535


def _desempacotar_goes_u16(ds: h5py.Dataset, mascara: np.ndarray) -> np.ndarray:
    """Desempacota variável `int16` com `_Unsigned='true'`, `scale_factor` e `add_offset`."""
    raw = np.asarray(ds[:], dtype=np.int16)[mascara].view(np.uint16)
    fator = float(np.asarray(ds.attrs["scale_factor"]).flat[0])
    offset = float(np.asarray(ds.attrs["add_offset"]).flat[0])
    val = raw.astype(np.float64) * fator + offset
    return np.where(raw == _FILL_U16, np.nan, val)


def extrair_flashes_brasil_netcdf(
    conteudo_nc: bytes,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extrai flashes de qualidade (`flag == 0`) dentro do recorte Brasil de um `.nc` GOES-19 GLM."""
    with h5py.File(io.BytesIO(conteudo_nc), "r") as f:
        if "flash_lat" not in f or f["flash_lat"].shape[0] == 0:
            return None
        lats = np.asarray(f["flash_lat"][:], dtype=np.float32)
        lons = np.asarray(f["flash_lon"][:], dtype=np.float32)
        qflags = np.asarray(f["flash_quality_flag"][:], dtype=np.int16).view(np.uint16)

        mascara = (
            (qflags == 0)
            & np.isfinite(lats)
            & np.isfinite(lons)
            & (lats >= BBOX_BRASIL_PARDIG["lat_min"])
            & (lats <= BBOX_BRASIL_PARDIG["lat_max"])
            & (lons >= BBOX_BRASIL_PARDIG["lon_min"])
            & (lons <= BBOX_BRASIL_PARDIG["lon_max"])
        )
        if not np.any(mascara):
            return None

        prod_s = float(f["product_time"][()]) + _EPOCA_J2000_S
        off_s = _desempacotar_goes_u16(f["flash_time_offset_of_first_event"], mascara)
        validos_off = np.isfinite(off_s)
        if not np.any(validos_off):
            return None
        ts_us = np.round((prod_s + off_s[validos_off]) * 1_000_000.0).astype(np.int64)
        energia_fj = (
            _desempacotar_goes_u16(f["flash_energy"], mascara)[validos_off] * 1e15
        ).astype(np.float32)
        area_km2 = (
            _desempacotar_goes_u16(f["flash_area"], mascara)[validos_off] / 1e6
        ).astype(np.float32)
        return ts_us, lats[mascara][validos_off], lons[mascara][validos_off], energia_fj, area_km2


async def listar_chaves_glm_hora(
    cliente: httpx.AsyncClient,
    dia: date,
    hora_utc: int,
    url_base_s3: str = URL_GOES19_S3,
    atraso_retry_s: float = 0.4,
) -> list[str]:
    """Lista todas as chaves `.nc` disponíveis para `(dia, hora_utc)` no bucket `noaa-goes19`."""
    doy = dia.timetuple().tm_yday
    prefixo = f"GLM-L2-LCFA/{dia.year:04d}/{doy:03d}/{hora_utc:02d}/"
    url = f"{url_base_s3.rstrip('/')}/?list-type=2&prefix={prefixo}&max-keys=1000"
    resp = await requisitar_com_retry(cliente, "GET", url, atraso_retry_s=atraso_retry_s)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return sorted(
        el.text
        for el in root.findall("s3:Contents/s3:Key", _NS_S3)
        if el.text and el.text.endswith(".nc")
    )


async def coletar_dia_goes19_glm(
    dia: date,
    horas_utc: tuple[int, ...] = tuple(range(24)),
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
    concorrencia_http: int = 32,
    url_base_s3: str = URL_GOES19_S3,
    atraso_retry_s: float = 0.4,
    endereco_local: str | None = None,
) -> dict[str, object]:
    """Baixa e agrega todos os raios reais do Brasil em `dia` via NOAA GOES-19 GLM (`$0,00`)."""
    base = dir_saida or (DIR_PARQUET_OBSERVACOES / "goes19_glm")
    pasta = base / f"ano={dia.year:04d}" / f"mes={dia.month:02d}" / f"dia={dia.day:02d}"
    arq_flashes = pasta / "flashes.parquet"
    arq_grade = pasta / "grade_horaria.parquet"

    if not sobrescrever and arq_flashes.exists() and arq_grade.exists():
        return {
            "dia": dia.isoformat(),
            "status": "ja_existente",
            "tamanho_bytes": arq_flashes.stat().st_size + arq_grade.stat().st_size,
        }

    limites = httpx.Limits(
        max_connections=concorrencia_http + 8,
        max_keepalive_connections=concorrencia_http,
    )
    semaforo = asyncio.Semaphore(concorrencia_http)
    base_url = url_base_s3.rstrip("/")

    async with httpx.AsyncClient(
        timeout=30.0,
        limits=limites,
        transport=httpx.AsyncHTTPTransport(retries=3, local_address=endereco_local),
    ) as cliente:
        listas = await asyncio.gather(
            *(
                listar_chaves_glm_hora(
                    cliente, dia, h, url_base_s3=base_url, atraso_retry_s=atraso_retry_s
                )
                for h in horas_utc
            )
        )
        chaves = [k for sub in listas for k in sub]
        if not chaves:
            return {"dia": dia.isoformat(), "status": "sem_arquivos", "arquivos": 0}

        async def _baixar_e_extrair(
            chave: str,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
            async with semaforo:
                resp = await requisitar_com_retry(
                    cliente, "GET", f"{base_url}/{chave}", atraso_retry_s=atraso_retry_s
                )
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return extrair_flashes_brasil_netcdf(resp.content)

        resultados = await asyncio.gather(*(_baixar_e_extrair(k) for k in chaves))

    blocos = [r for r in resultados if r is not None]
    pasta.mkdir(parents=True, exist_ok=True)

    if blocos:
        ts_us = np.concatenate([b[0] for b in blocos])
        lats = np.concatenate([b[1] for b in blocos])
        lons = np.concatenate([b[2] for b in blocos])
        energias = np.concatenate([b[3] for b in blocos])
        areas = np.concatenate([b[4] for b in blocos])

        df_flashes = pl.DataFrame(
            {
                "timestamp_utc": pl.Series(ts_us).cast(pl.Datetime("us", "UTC")),
                "latitude": pl.Series(lats, dtype=pl.Float32),
                "longitude": pl.Series(lons, dtype=pl.Float32),
                "energia_fj": pl.Series(energias, dtype=pl.Float32),
                "area_km2": pl.Series(areas, dtype=pl.Float32),
            }
        ).sort("timestamp_utc")

        idx_lat = np.clip(np.rint((lats + 90.0) * 10.0).astype(np.int16), 0, 1800)
        lon_360 = np.mod(lons, 360.0)
        idx_lon = (np.rint(lon_360 * 10.0).astype(np.int16)) % 3600
        hora_us = (ts_us // 3_600_000_000) * 3_600_000_000

        df_grade = (
            pl.DataFrame(
                {
                    "hora_utc": pl.Series(hora_us).cast(pl.Datetime("us", "UTC")),
                    "idx_lat": pl.Series(idx_lat, dtype=pl.Int16),
                    "idx_lon": pl.Series(idx_lon, dtype=pl.Int16),
                    "energia_fj": pl.Series(energias, dtype=pl.Float32),
                }
            )
            .group_by(["hora_utc", "idx_lat", "idx_lon"])
            .agg(
                pl.len().cast(pl.Int32).alias("total_flashes"),
                pl.col("energia_fj").sum().cast(pl.Float32).alias("energia_total_fj"),
            )
            .sort(["hora_utc", "idx_lat", "idx_lon"])
        )
    else:
        df_flashes = pl.DataFrame(
            schema={
                "timestamp_utc": pl.Datetime("us", "UTC"),
                "latitude": pl.Float32,
                "longitude": pl.Float32,
                "energia_fj": pl.Float32,
                "area_km2": pl.Float32,
            }
        )
        df_grade = pl.DataFrame(
            schema={
                "hora_utc": pl.Datetime("us", "UTC"),
                "idx_lat": pl.Int16,
                "idx_lon": pl.Int16,
                "total_flashes": pl.Int32,
                "energia_total_fj": pl.Float32,
            }
        )

    tmp_f = pasta / "flashes.parquet.tmp"
    tmp_g = pasta / "grade_horaria.parquet.tmp"
    df_flashes.write_parquet(tmp_f, compression="zstd", compression_level=6)
    df_grade.write_parquet(tmp_g, compression="zstd", compression_level=5)
    tmp_f.replace(arq_flashes)
    tmp_g.replace(arq_grade)

    return {
        "dia": dia.isoformat(),
        "status": "ok",
        "arquivos": len(chaves),
        "total_flashes": df_flashes.height,
        "celulas_hora": df_grade.height,
        "tamanho_bytes": arq_flashes.stat().st_size + arq_grade.stat().st_size,
    }
