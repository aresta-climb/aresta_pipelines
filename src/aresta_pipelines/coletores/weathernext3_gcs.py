# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor direto assíncrono do Google DeepMind WeatherNext 3 (`res_0p1`) via GCS Zarr v3 (`$0,00`).

Lê os shards `sharding_indexed` (`[1, 48, 405, 360]`, inner chunks `[1, 48, 45, 45]`, Blosc/Zstd)
de `gs://weathernext_3_0_0_statistics/zarr/predictions.zarr/res_0p1` via `httpx` com Range
coalescido e OAuth2 ADC, suportando tanto as 4 rodadas principais de `168 h` (`00/06/12/18Z`)
quanto as 20 rodadas horárias intermediárias de `48 h`.
"""

from __future__ import annotations

import asyncio
import math
import struct
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import google.auth
import httpx
import numcodecs.blosc as blosc
import numpy as np
import polars as pl
import zstandard as zstd
from google.auth.transport.requests import Request

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.configuracao import (
    DIR_PARQUET_MALHA,
    DIR_PARQUET_PREVISOES,
    HORIZONTE_ANALISE_HORAS,
    HORIZONTE_INTERMEDIARIO_WN3_HORAS,
    URL_WEATHERNEXT_SPATIAL_META,
    URL_WEATHERNEXT_STATS_BASE,
    VARIAVEIS_WEATHERNEXT_3,
)

_EPOCA_WN3 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
_ZERO_KELVIN = 273.15
SHARD_T = 48
SHARD_Y = 405
SHARD_X = 360
INNER_Y = 45
INNER_X = 45
NY_INNER = SHARD_Y // INNER_Y  # 9
NX_INNER = SHARD_X // INNER_X  # 8
TOTAL_INNER = NY_INNER * NX_INNER  # 72
INDEX_TAIL_BYTES = TOTAL_INNER * 16 + 4  # 1156 bytes
MISSING_SENTINEL = (1 << 64) - 1

CONVERSOES_WN3: tuple[tuple[str, str, str], ...] = (
    ("temperature_2m_mean", "temp_c", "k_para_c"),
    ("temperature_2m_p10", "temp_p10_c", "k_para_c"),
    ("temperature_2m_p50", "temp_p50_c", "k_para_c"),
    ("temperature_2m_p90", "temp_p90_c", "k_para_c"),
    ("dewpoint_temperature_2m_mean", "ponto_orvalho_c", "k_para_c"),
    ("total_precipitation_1hr_mean", "chuva_mm", "m_para_mm"),
    ("total_precipitation_1hr_p10", "chuva_p10_mm", "m_para_mm"),
    ("total_precipitation_1hr_p25", "chuva_p25_mm", "m_para_mm"),
    ("total_precipitation_1hr_p50", "chuva_p50_mm", "m_para_mm"),
    ("total_precipitation_1hr_p75", "chuva_p75_mm", "m_para_mm"),
    ("total_precipitation_1hr_p90", "chuva_p90_mm", "m_para_mm"),
    ("imerg_tp_1hr_mean", "chuva_imerg_mm", "m_para_mm"),
    ("imerg_tp_1hr_p50", "chuva_imerg_p50_mm", "m_para_mm"),
    ("imerg_tp_1hr_p90", "chuva_imerg_p90_mm", "m_para_mm"),
    ("wind_speed_10m_mean", "vento_kmh", "ms_para_kmh"),
    ("wind_speed_10m_p90", "vento_p90_kmh", "ms_para_kmh"),
    ("u_component_of_wind_10m_mean", "vento_u_ms", "identidade"),
    ("v_component_of_wind_10m_mean", "vento_v_ms", "identidade"),
    ("total_cloud_cover_mean", "cobertura_nuvens_pct", "frac_para_pct"),
    ("low_cloud_cover_mean", "nuvens_baixas_pct", "frac_para_pct"),
    ("surface_solar_radiation_downwards_1hr_mean", "radiacao_solar_wm2", "jm2_para_wm2"),
    (
        "total_sky_direct_solar_radiation_at_surface_1hr_mean",
        "radiacao_solar_direta_wm2",
        "jm2_para_wm2",
    ),
    ("mean_sea_level_pressure_mean", "pressao_nivel_mar_hpa", "pa_para_hpa"),
)


def obter_token_adc() -> str:  # pragma: no cover
    """Obtém token OAuth2 via Application Default Credentials do GCP para leitura no GCS."""
    creds, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/devstorage.read_only"]
    )
    creds.refresh(Request())
    if not creds.token:
        raise RuntimeError("Falha ao obter token OAuth2 ADC para GCS.")
    return str(creds.token)


def horizonte_alvo_rodada(
    hora_utc: int,
    horizonte_principal_h: int = HORIZONTE_ANALISE_HORAS,
    horizonte_intermediario_h: int = HORIZONTE_INTERMEDIARIO_WN3_HORAS,
) -> int:
    """Retorna o horizonte alvo: `168 h` nas rodadas `00/06/12/18Z` e `48 h` nas horárias."""
    return horizonte_principal_h if hora_utc in (0, 6, 12, 18) else horizonte_intermediario_h


def _aplicar_conversao(arr: np.ndarray, tipo: str) -> np.ndarray:
    a = arr.astype(np.float32, copy=False)
    if tipo == "k_para_c":
        return a - np.float32(_ZERO_KELVIN)
    if tipo == "m_para_mm":
        out = a * np.float32(1000.0)
        return np.where(np.isfinite(out) & (out < 0), np.float32(0.0), out)
    if tipo == "ms_para_kmh":
        return a * np.float32(3.6)
    if tipo == "frac_para_pct":
        return a * np.float32(100.0)
    if tipo == "jm2_para_wm2":
        return a / np.float32(3600.0)
    if tipo == "pa_para_hpa":
        return a / np.float32(100.0)
    return a


def indice_init_para_utc(init_utc: datetime) -> int:
    """Calcula o índice horário desde `2024-01-01T00:00:00Z` no Zarr `predictions.zarr`."""
    return round((init_utc - _EPOCA_WN3).total_seconds() / 3600.0)


def coalescer_ranges(
    itens: list[tuple[int, int, int]],
    gap_max_bytes: int = 384 * 1024,
    max_bloco_bytes: int = 4 * 1024 * 1024,
) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """Agrupa `(chunk_idx, offset, nbytes)` ordenados por offset em poucas requisições HTTP Range."""
    if not itens:
        return []
    ordenados = sorted(itens, key=lambda t: t[1])
    grupos: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    ini = ordenados[0][1]
    fim = ordenados[0][1] + ordenados[0][2]
    membros = [ordenados[0]]

    for item in ordenados[1:]:
        _, off, nb = item
        novo_fim = max(fim, off + nb)
        if off - fim <= gap_max_bytes and (novo_fim - ini) <= max_bloco_bytes:
            fim = novo_fim
            membros.append(item)
        else:
            grupos.append((ini, fim, membros))
            ini = off
            fim = off + nb
            membros = [item]
    grupos.append((ini, fim, membros))
    return grupos


async def _get_com_retry(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    url: str,
    headers: dict[str, str],
    atraso_retry_s: float,
) -> httpx.Response:
    async with semaforo:
        return await requisitar_com_retry(
            cliente, "GET", url, headers=headers, tentativas=5, atraso_retry_s=atraso_retry_s
        )


async def obter_publicado_em_utc(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    headers_auth: dict[str, str],
    init_dt: datetime,
    url_spatial_meta: str = URL_WEATHERNEXT_SPATIAL_META,
    atraso_retry_s: float = 0.5,
) -> datetime | None:
    """Consulta o timestamp oficial de `BQ_picked_grid_0p1deg` (ou `success`) no bucket espacial."""
    carimbo = init_dt.strftime("%Y%m%d_%Hhr_01_preds")
    base = url_spatial_meta.rstrip("/")
    for marcador in ("BQ_picked_grid_0p1deg", "success"):
        obj = f"weathernext_3_0_0_statistics/zarr/2026_to_present/{carimbo}/{marcador}"
        obj_enc = obj.replace("/", "%2F")
        resp = await _get_com_retry(
            cliente, semaforo, f"{base}/{obj_enc}", headers_auth, atraso_retry_s
        )
        if resp.status_code == 200:
            dados = resp.json()
            ts_str = dados.get("timeCreated") or dados.get("updated")
            if isinstance(ts_str, str):
                return datetime.fromisoformat(ts_str)
    return None


async def _carregar_vetores_controle(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    headers_auth: dict[str, str],
    url_stats_base: str,
    atraso_retry_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    base = url_stats_base.rstrip("/")

    async def _ler_1d(nome: str, dtype: str) -> np.ndarray:
        partes = []
        for idx_c in (0, 1):
            r = await _get_com_retry(
                cliente, semaforo, f"{base}/{nome}/c/{idx_c}", headers_auth, atraso_retry_s
            )
            if r.status_code == 404 and idx_c > 0:
                break
            r.raise_for_status()
            bruto = zstd.ZstdDecompressor().decompress(r.content)
            partes.append(np.frombuffer(bruto, dtype=dtype))
        return np.concatenate(partes)

    proc, ml = await asyncio.gather(
        _ler_1d("is_processed", "bool"),
        _ler_1d("max_lead_hours", "<i8"),
    )
    return proc, ml


async def _ler_shard_variavel(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    headers_auth: dict[str, str],
    url_stats_base: str,
    var_zarr: str,
    idx_init: int,
    t_bloco: int,
    sy: int,
    sx: int,
    mapa_inner: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    destino: np.ndarray,
    h_ef: int,
    tipo_conv: str,
    atraso_retry_s: float,
) -> None:
    url = f"{url_stats_base.rstrip('/')}/{var_zarr}/c/{idx_init}/{t_bloco}/{sy}/{sx}"
    r_idx = await _get_com_retry(
        cliente,
        semaforo,
        url,
        {**headers_auth, "Range": f"bytes=-{INDEX_TAIL_BYTES}"},
        atraso_retry_s,
    )
    if r_idx.status_code == 404:
        return
    r_idx.raise_for_status()
    pares = struct.unpack("<" + "QQ" * TOTAL_INNER, r_idx.content[: TOTAL_INNER * 16])

    requisitados: list[tuple[int, int, int]] = []
    for ic_idx in mapa_inner:
        off = pares[2 * ic_idx]
        nb = pares[2 * ic_idx + 1]
        if off == MISSING_SENTINEL or nb in (0, MISSING_SENTINEL):
            continue
        requisitados.append((ic_idx, off, nb))

    if not requisitados:
        return

    t0 = t_bloco * SHARD_T
    t1 = min(h_ef, t0 + SHARD_T)
    nt = t1 - t0
    grupos = coalescer_ranges(requisitados)

    async def _baixar_grupo(ini: int, fim: int, membros: list[tuple[int, int, int]]) -> None:
        r = await _get_com_retry(
            cliente,
            semaforo,
            url,
            {**headers_auth, "Range": f"bytes={ini}-{fim - 1}"},
            atraso_retry_s,
        )
        r.raise_for_status()
        buf = r.content
        for ic_idx, off, nb in membros:
            fatia = buf[off - ini : off - ini + nb]
            raw = blosc.decompress(fatia)
            arr = np.frombuffer(raw, dtype="<f4").reshape(SHARD_T, INNER_Y, INNER_X)
            ry, rx, pos_arr = mapa_inner[ic_idx]
            destino[pos_arr, t0:t1] = _aplicar_conversao(arr[:nt, ry, rx].T, tipo_conv)

    await asyncio.gather(*(_baixar_grupo(ini, fim, m) for ini, fim, m in grupos))


async def coletar_dia_weathernext3_gcs_async(
    dia: date,
    horas_utc: tuple[int, ...] = tuple(range(24)),
    horizonte_principal_h: int = HORIZONTE_ANALISE_HORAS,
    horizonte_intermediario_h: int = HORIZONTE_INTERMEDIARIO_WN3_HORAS,
    variaveis: tuple[str, ...] = VARIAVEIS_WEATHERNEXT_3,
    caminho_celulas: Path | None = None,
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
    concorrencia_http: int = 24,
    concorrencia_rodadas: int = 4,
    url_stats_base: str = URL_WEATHERNEXT_STATS_BASE,
    url_spatial_meta: str = URL_WEATHERNEXT_SPATIAL_META,
    provedor_token: Callable[[], str] = obter_token_adc,
    atraso_retry_s: float = 0.5,
    endereco_local: str | None = None,
) -> dict[str, object]:
    """Baixa rodadas de `dia` do WeatherNext 3 (`res_0p1`) via GCS Zarr v3 direto (`$0,00`).

    Grava 1 arquivo Parquet por dia (`ano=AAAA/mes=MM/dia=DD/dados.parquet`), cobrindo tanto
    as 4 rodadas principais de `168 h` (`00/06/12/18Z`) quanto as 20 rodadas horárias de `48 h`.
    """
    base = dir_saida or (DIR_PARQUET_PREVISOES / "weathernext_3" / "resolucao=0p1")
    pasta = base / f"ano={dia.year:04d}" / f"mes={dia.month:02d}" / f"dia={dia.day:02d}"
    arq_saida = pasta / "dados.parquet"

    if not sobrescrever and arq_saida.exists():
        return {
            "dia": dia.isoformat(),
            "status": "ja_existente",
            "tamanho_bytes": arq_saida.stat().st_size,
        }

    arq_cel = caminho_celulas or (DIR_PARQUET_MALHA / "celulas_por_modelo" / "weathernext_3.parquet")
    df_cel = pl.read_parquet(arq_cel).sort(["idx_y", "idx_x"])
    celula_ids = df_cel["celula_id"].to_list()
    ys = df_cel["idx_y"].to_numpy()
    xs = df_cel["idx_x"].to_numpy()
    n_cel = len(celula_ids)

    estrutura_shards: dict[tuple[int, int], dict[int, list[tuple[int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pos, (y, x) in enumerate(zip(ys.tolist(), xs.tolist(), strict=True)):
        sy, sx = y // SHARD_Y, x // SHARD_X
        iy, ix = (y % SHARD_Y) // INNER_Y, (x % SHARD_X) // INNER_X
        ic_idx = iy * NX_INNER + ix
        estrutura_shards[(sy, sx)][ic_idx].append((y % INNER_Y, x % INNER_X, pos))

    shards_prontos = {
        chave_shard: {
            ic_idx: (
                np.array([t[0] for t in lista], dtype=np.int32),
                np.array([t[1] for t in lista], dtype=np.int32),
                np.array([t[2] for t in lista], dtype=np.int32),
            )
            for ic_idx, lista in mapa_ic.items()
        }
        for chave_shard, mapa_ic in estrutura_shards.items()
    }

    token = provedor_token()
    headers_auth = {"Authorization": f"Bearer {token}"}
    semaforo = asyncio.Semaphore(concorrencia_http)
    limites = httpx.Limits(
        max_connections=concorrencia_http + 8,
        max_keepalive_connections=concorrencia_http,
    )

    vars_ativas = [
        (var_zarr, col_nome, conv)
        for var_zarr, col_nome, conv in CONVERSOES_WN3
        if var_zarr in variaveis
    ]

    async with httpx.AsyncClient(
        timeout=45.0,
        limits=limites,
        transport=httpx.AsyncHTTPTransport(retries=3, local_address=endereco_local),
    ) as cliente:
        proc_arr, ml_arr = await _carregar_vetores_controle(
            cliente, semaforo, headers_auth, url_stats_base, atraso_retry_s
        )

        candidatas: list[tuple[datetime, int, int]] = []
        for h in horas_utc:
            init_dt = datetime(dia.year, dia.month, dia.day, h, 0, tzinfo=UTC)
            idx_init = indice_init_para_utc(init_dt)
            if not (0 <= idx_init < len(proc_arr)):
                continue
            if not bool(proc_arr[idx_init]) or int(ml_arr[idx_init]) <= 0:
                continue
            h_alvo = horizonte_alvo_rodada(h, horizonte_principal_h, horizonte_intermediario_h)
            h_ef = min(h_alvo, int(ml_arr[idx_init]))
            candidatas.append((init_dt, idx_init, h_ef))

        if not candidatas:
            return {"dia": dia.isoformat(), "status": "sem_rodadas", "rodadas": 0}

        pubs = await asyncio.gather(
            *(
                obter_publicado_em_utc(
                    cliente, semaforo, headers_auth, init_dt, url_spatial_meta, atraso_retry_s
                )
                for init_dt, _, _ in candidatas
            )
        )
        rodadas_validas = [
            (init_dt, idx_init, h_ef, pub_dt)
            for (init_dt, idx_init, h_ef), pub_dt in zip(candidatas, pubs, strict=True)
        ]

        sem_rodadas = asyncio.Semaphore(concorrencia_rodadas)

        async def _coletar_rodada(
            init_dt: datetime,
            idx_init: int,
            h_ef: int,
            pub_dt: datetime | None,
        ) -> pl.DataFrame:
            async with sem_rodadas:
                n_t_blocos = math.ceil(h_ef / SHARD_T)
                matrizes = {
                    col_nome: np.full((n_cel, h_ef), np.nan, dtype=np.float32)
                    for _, col_nome, _ in vars_ativas
                }

                tarefas = [
                    _ler_shard_variavel(
                        cliente=cliente,
                        semaforo=semaforo,
                        headers_auth=headers_auth,
                        url_stats_base=url_stats_base,
                        var_zarr=var_zarr,
                        idx_init=idx_init,
                        t_bloco=t_bloco,
                        sy=sy,
                        sx=sx,
                        mapa_inner=mapa_ic,
                        destino=matrizes[col_nome],
                        h_ef=h_ef,
                        tipo_conv=conv,
                        atraso_retry_s=atraso_retry_s,
                    )
                    for var_zarr, col_nome, conv in vars_ativas
                    for t_bloco in range(n_t_blocos)
                    for (sy, sx), mapa_ic in shards_prontos.items()
                ]
                await asyncio.gather(*tarefas)

                dados_vars = {k: np.ascontiguousarray(v).ravel() for k, v in matrizes.items()}
                u = dados_vars.get("vento_u_ms")
                v = dados_vars.get("vento_v_ms")
                if u is not None and v is not None:
                    dir_g = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
                    dados_vars["vento_dir_graus"] = dir_g.astype(np.float32)

                lead_arr = np.tile(np.arange(1, h_ef + 1, dtype=np.int16), n_cel)
                cel_col = np.repeat(celula_ids, h_ef)
                init_us = int(init_dt.timestamp() * 1_000_000)
                valid_us = init_us + lead_arr.astype(np.int64) * 3_600_000_000

                colunas: dict[str, object] = {
                    "reference_time_utc": pl.Series(
                        np.full(n_cel * h_ef, init_us, dtype=np.int64)
                    ).cast(pl.Datetime("us", "UTC")),
                    "created_at_utc": pl.Series(
                        [pub_dt] * (n_cel * h_ef),
                        dtype=pl.Datetime("us", "UTC"),
                    ),
                    "valid_time_utc": pl.Series(valid_us).cast(pl.Datetime("us", "UTC")),
                    "lead_hours": pl.Series(lead_arr, dtype=pl.Int16),
                    "celula_id": pl.Series(cel_col, dtype=pl.String),
                }
                for col_nome, vec in dados_vars.items():
                    colunas[col_nome] = pl.Series(vec, dtype=pl.Float32)

                return pl.DataFrame(colunas)

        dfs_rodadas = list(
            await asyncio.gather(*(_coletar_rodada(*r) for r in rodadas_validas))
        )

    df_dia = pl.concat(dfs_rodadas, how="vertical")
    pasta.mkdir(parents=True, exist_ok=True)
    tmp = pasta / "dados.parquet.tmp"
    df_dia.write_parquet(tmp, compression="zstd", compression_level=5)
    tmp.replace(arq_saida)

    return {
        "dia": dia.isoformat(),
        "status": "ok",
        "shards_espaciais": len(shards_prontos),
        "inner_chunks_espaciais": sum(len(m) for m in shards_prontos.values()),
        "rodadas": len(rodadas_validas),
        "rodadas_utc": [r[0].strftime("%H%MZ") for r in rodadas_validas],
        "latencias_h": [
            round((r[3] - r[0]).total_seconds() / 3600.0, 2) if r[3] else None
            for r in rodadas_validas
        ],
        "total_linhas": df_dia.height,
        "tamanho_bytes": arq_saida.stat().st_size,
    }
