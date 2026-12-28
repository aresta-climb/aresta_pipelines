# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor assíncrono de chuva horária CPTEC/INPE MERGE (`0,10°`, América do Sul, GRIB2 via `gribberish`).

O produto MERGE do CPTEC/INPE funde estimativa satelital GPM/IMERG com a rede de pluviômetros
da América do Sul em grade regular `0,10°` (`701 × 493`). Cada arquivo `MERGE_CPTEC_AAAAMMDDHH.grib2`
contém a chuva acumulada (`PREC`, `kg m^-2` = `mm`) na hora encerrada em `HH:00 UTC` (`[HH-1, HH)`).

Lê cada `.grib2` diretamente em memória com `gribberish` (Rust puro, sem `eccodes`), recorta o
retângulo Brasil (`BBOX_BRASIL_PARDIG`), converte longitudes `[0, 360)` para `[-180, 180]` e grava
em formato esparso (`chuva_mm > 0`) dois Parquets (`zstd`) por dia:
- `dados.parquet`: células positivas (`hora_fim_utc`, `latitude`, `longitude`, `chuva_mm`);
- `quadros.parquet`: status por hora (`ok` ou `ausente_404`) para distinguir hora seca de falha.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from pathlib import Path

import gribberish
import httpx
import numpy as np
import polars as pl

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.configuracao import (
    BBOX_BRASIL_PARDIG,
    DIR_PARQUET_OBSERVACOES,
    URL_INPE_MERGE_HOURLY,
)


def extrair_chuva_brasil_grib2(
    conteudo_grib2: bytes,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decodifica a mensagem `PREC` de um GRIB2 do INPE MERGE e retorna `(lat, lon, chuva_mm)` > 0 no Brasil."""
    meta = gribberish.parse_grib_message_metadata(conteudo_grib2, 0)
    if meta.var_abbrev != "PREC":
        raise ValueError(
            f"Variável GRIB2 inesperada no INPE MERGE: '{meta.var_abbrev}' (esperado 'PREC')."
        )

    lat_raw, lon_raw = meta.latlng()
    lat = np.asarray(lat_raw, dtype=np.float64)
    lon_arr = np.asarray(lon_raw, dtype=np.float64)
    lon = np.where(lon_arr > 180.0, lon_arr - 360.0, lon_arr)

    m_lat = (lat >= BBOX_BRASIL_PARDIG["lat_min"]) & (lat <= BBOX_BRASIL_PARDIG["lat_max"])
    m_lon = (lon >= BBOX_BRASIL_PARDIG["lon_min"]) & (lon <= BBOX_BRASIL_PARDIG["lon_max"])
    vazio = np.empty(0, dtype=np.float32)
    if not np.any(m_lat) or not np.any(m_lon):
        return vazio, vazio, vazio

    arr = gribberish.parse_grib_array(conteudo_grib2, 0).reshape(meta.grid_shape)
    sub = arr[np.ix_(m_lat, m_lon)]
    iy, ix = np.where(np.isfinite(sub) & (sub > 0.0))
    if len(iy) == 0:
        return vazio, vazio, vazio

    lats_br = lat[m_lat]
    lons_br = lon[m_lon]
    return (
        lats_br[iy].astype(np.float32),
        lons_br[ix].astype(np.float32),
        sub[iy, ix].astype(np.float32),
    )


async def coletar_dia_inpe_merge(
    dia: date,
    horas_utc: tuple[int, ...] = tuple(range(24)),
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
    concorrencia_http: int = 8,
    url_base: str = URL_INPE_MERGE_HOURLY,
    atraso_retry_s: float = 0.5,
    endereco_local: str | None = None,
) -> dict[str, object]:
    """Baixa as 24 horas do CPTEC/INPE MERGE em `dia` e grava Parquets esparsos (`zstd`)."""
    base = dir_saida or (DIR_PARQUET_OBSERVACOES / "inpe_merge")
    pasta = base / f"ano={dia.year:04d}" / f"mes={dia.month:02d}" / f"dia={dia.day:02d}"
    arq_dados = pasta / "dados.parquet"
    arq_quadros = pasta / "quadros.parquet"

    if not sobrescrever and arq_dados.exists() and arq_quadros.exists():
        return {
            "dia": dia.isoformat(),
            "status": "ja_existente",
            "tamanho_bytes": arq_dados.stat().st_size + arq_quadros.stat().st_size,
        }

    base_url = url_base.rstrip("/")
    dia_compacto = dia.strftime("%Y%m%d")
    semaforo = asyncio.Semaphore(concorrencia_http)
    limites = httpx.Limits(
        max_connections=concorrencia_http + 4,
        max_keepalive_connections=concorrencia_http,
    )

    async with httpx.AsyncClient(
        timeout=30.0,
        limits=limites,
        transport=httpx.AsyncHTTPTransport(retries=3, local_address=endereco_local),
    ) as cliente:

        async def _baixar_hora(
            hora: int,
        ) -> tuple[datetime, str, np.ndarray, np.ndarray, np.ndarray]:
            ts = datetime(dia.year, dia.month, dia.day, hora, 0, tzinfo=UTC)
            url = (
                f"{base_url}/{dia.year:04d}/{dia.month:02d}/{dia.day:02d}/"
                f"MERGE_CPTEC_{dia_compacto}{hora:02d}.grib2"
            )
            async with semaforo:
                resp = await requisitar_com_retry(
                    cliente, "GET", url, atraso_retry_s=atraso_retry_s
                )
                if resp.status_code == 404:
                    vazio = np.empty(0, dtype=np.float32)
                    return ts, "ausente_404", vazio, vazio, vazio
                resp.raise_for_status()
                lats, lons, mm = extrair_chuva_brasil_grib2(resp.content)
                return ts, "ok", lats, lons, mm

        resultados = await asyncio.gather(*(_baixar_hora(h) for h in horas_utc))

    horas_ok = sum(1 for _, st, _, _, _ in resultados if st == "ok")
    if horas_ok == 0:
        return {"dia": dia.isoformat(), "status": "sem_arquivos", "horas_ok": 0}

    ts_blocos: list[np.ndarray] = []
    lat_blocos: list[np.ndarray] = []
    lon_blocos: list[np.ndarray] = []
    mm_blocos: list[np.ndarray] = []
    quadros_reg: list[dict[str, object]] = []

    for ts, st, lats, lons, mm in resultados:
        n_pos = len(mm)
        if st == "ok":
            max_mm: float | None = float(mm.max()) if n_pos > 0 else 0.0
        else:
            max_mm = None
        quadros_reg.append(
            {
                "hora_fim_utc": ts,
                "status": st,
                "celulas_positivas": n_pos,
                "chuva_max_mm": max_mm,
            }
        )
        if n_pos > 0:
            ts_us = int(ts.timestamp() * 1_000_000)
            ts_blocos.append(np.full(n_pos, ts_us, dtype=np.int64))
            lat_blocos.append(lats)
            lon_blocos.append(lons)
            mm_blocos.append(mm)

    if ts_blocos:
        df_dados = pl.DataFrame(
            {
                "hora_fim_utc": pl.Series(np.concatenate(ts_blocos)).cast(
                    pl.Datetime("us", "UTC")
                ),
                "latitude": pl.Series(np.concatenate(lat_blocos), dtype=pl.Float32),
                "longitude": pl.Series(np.concatenate(lon_blocos), dtype=pl.Float32),
                "chuva_mm": pl.Series(np.concatenate(mm_blocos), dtype=pl.Float32),
            }
        )
    else:
        df_dados = pl.DataFrame(
            schema={
                "hora_fim_utc": pl.Datetime("us", "UTC"),
                "latitude": pl.Float32,
                "longitude": pl.Float32,
                "chuva_mm": pl.Float32,
            }
        )

    df_quadros = pl.DataFrame(
        quadros_reg,
        schema={
            "hora_fim_utc": pl.Datetime("us", "UTC"),
            "status": pl.String,
            "celulas_positivas": pl.Int32,
            "chuva_max_mm": pl.Float32,
        },
    )

    pasta.mkdir(parents=True, exist_ok=True)
    tmp_d = pasta / "dados.parquet.tmp"
    tmp_q = pasta / "quadros.parquet.tmp"
    df_dados.write_parquet(tmp_d, compression="zstd", compression_level=6)
    df_quadros.write_parquet(tmp_q, compression="zstd", compression_level=5)
    tmp_d.replace(arq_dados)
    tmp_q.replace(arq_quadros)

    return {
        "dia": dia.isoformat(),
        "status": "ok",
        "horas_ok": horas_ok,
        "linhas_positivas": df_dados.height,
        "tamanho_bytes": arq_dados.stat().st_size + arq_quadros.stat().st_size,
    }
