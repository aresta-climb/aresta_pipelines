# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor de ensembles via `ensemble-api.open-meteo.com` (roteado pelo proxy da `vm-servicos`).

Atua exclusivamente como complemento para os 5 ensembles cujos membros individuais não estão
disponíveis no S3 público nem na Dynamical.org (`icon_global` 40 m., `gem_global` 21 m.,
`ukmo_global_ensemble_20km` 18 m., `google_weathernext2_ensemble` 64 m., `ncep_aigefs025` 31 m.)
e para o `CAPE` membro a membro dos ensembles físicos (`ecmwf_ifs025`, `gfs025`).

Só dispara quando o `static/meta.json` correspondente no S3 indicar uma rodada nova, faz
micro-lotes espaçados para evitar `HTTP 429` e grava membros brutos de precipitação (arredondados
em `0,1 mm`) + quantis resumidos das demais variáveis em Parquet (`zstd`) no R2 privado.
"""

from __future__ import annotations

import asyncio
import io
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
import numpy as np
import polars as pl

from aresta_pipelines.coletores.http_resiliente import (
    extrair_motivo_erro_http,
    requisitar_com_retry,
)
from aresta_pipelines.configuracao import URL_OPENMETEO_S3
from aresta_pipelines.producao.pontos_producao import (
    CelulaProducao,
    PontoProducao,
    deduplicar_celulas_grade_regular,
)
from aresta_pipelines.producao.r2_sigv4 import InterfaceClienteR2

URL_ENSEMBLE_API_PADRAO = "https://ensemble-api.open-meteo.com/v1/ensemble"
# Teto alvo abaixo de 600 chamadas ponderadas/min para deixar margem de 30% ao aresta_backend no mesmo IP
TETO_CHAMADAS_PONDERADAS_POR_MINUTO = 420.0


@dataclass(frozen=True)
class DefinicaoEnsembleApi:
    """Especificação de um modelo coletado em micro-lotes espaçados via `ensemble-api`."""

    fonte_id: str
    modelo_api: str
    s3_meta_id: str
    variaveis: tuple[str, ...]
    passo_graus: float
    ny_grade: int
    nx_grade: int
    n_membros: int = 1


def calcular_pausa_segura_lote_s(
    spec: DefinicaoEnsembleApi,
    tamanho_lote: int,
    forecast_days: int,
    teto_chamadas_por_minuto: float = TETO_CHAMADAS_PONDERADAS_POR_MINUTO,
) -> float:
    """Calcula a pausa mínima entre lotes segundo a fórmula ponderada do Open-Meteo (< 600 chamadas/min)."""
    peso_lote = tamanho_lote * (forecast_days / 14.0) * ((len(spec.variaveis) * spec.n_membros) / 10.0)
    return max(0.0, (peso_lote / teto_chamadas_por_minuto) * 60.0)


MODELOS_ENSEMBLE_API: tuple[DefinicaoEnsembleApi, ...] = (
    DefinicaoEnsembleApi(
        fonte_id="dwd_icon_global_eps",
        modelo_api="icon_global",
        s3_meta_id="dwd_icon_global_eps_native",
        variaveis=("precipitation", "temperature_2m", "relative_humidity_2m", "wind_speed_10m"),
        passo_graus=0.25,
        ny_grade=721,
        nx_grade=1440,
        n_membros=40,
    ),
    DefinicaoEnsembleApi(
        fonte_id="cmc_gem_geps",
        modelo_api="gem_global",
        s3_meta_id="cmc_gem_geps",
        variaveis=("precipitation", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "cape"),
        passo_graus=0.5,
        ny_grade=361,
        nx_grade=720,
        n_membros=21,
    ),
    DefinicaoEnsembleApi(
        fonte_id="ukmo_global_ensemble_20km",
        modelo_api="ukmo_global_ensemble_20km",
        s3_meta_id="ukmo_global_ensemble_20km",
        variaveis=("precipitation", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "cape"),
        passo_graus=0.2,
        ny_grade=901,
        nx_grade=1800,
        n_membros=18,
    ),
    DefinicaoEnsembleApi(
        fonte_id="google_weathernext2_ensemble",
        modelo_api="google_weathernext2_ensemble",
        s3_meta_id="google_weathernext2_ensemble",
        variaveis=("precipitation", "temperature_2m", "wind_speed_10m"),
        passo_graus=0.25,
        ny_grade=721,
        nx_grade=1440,
        n_membros=64,
    ),
    DefinicaoEnsembleApi(
        fonte_id="ncep_aigefs025",
        modelo_api="ncep_aigefs025",
        s3_meta_id="ncep_aigefs025",
        variaveis=("precipitation", "temperature_2m", "wind_speed_10m"),
        passo_graus=0.25,
        ny_grade=721,
        nx_grade=1440,
        n_membros=31,
    ),
    DefinicaoEnsembleApi(
        fonte_id="ecmwf_ifs025_ensemble_cape",
        modelo_api="ecmwf_ifs025",
        s3_meta_id="ecmwf_ifs025_ensemble",
        variaveis=("cape",),
        passo_graus=0.25,
        ny_grade=721,
        nx_grade=1440,
        n_membros=51,
    ),
    DefinicaoEnsembleApi(
        fonte_id="ncep_gefs025_cape",
        modelo_api="gfs025",
        s3_meta_id="ncep_gefs025",
        variaveis=("cape",),
        passo_graus=0.25,
        ny_grade=721,
        nx_grade=1440,
        n_membros=31,
    ),
)


def _extrair_matriz_membros(hourly: dict[str, object], prefixo_var: str, n_t: int) -> np.ndarray | None:
    """Agrupa todas as chaves `{prefixo_var}` / `{prefixo_var}_memberNN` em matriz `(M, T)` float32."""
    chaves = sorted(
        k
        for k in hourly
        if k == prefixo_var or k.startswith(f"{prefixo_var}_member")
    )
    if not chaves:
        return None
    linhas: list[np.ndarray] = []
    for k in chaves:
        vals = hourly[k]
        assert isinstance(vals, list)
        arr = np.array([np.nan if v is None else float(v) for v in vals[:n_t]], dtype=np.float32)
        linhas.append(arr)
    mat = np.vstack(linhas)
    if not np.any(np.isfinite(mat)):
        return None
    return mat


def _resumir_celula_ensemble_api(
    cel: CelulaProducao,
    payload: dict[str, object],
    init_ts: int,
    avail_ts: int,
) -> pl.DataFrame | None:
    """Converte o JSON `hourly` de uma célula em DataFrame com membros brutos de chuva + quantis."""
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        return None
    tempos_str = hourly.get("time")
    if not isinstance(tempos_str, list) or not tempos_str:
        return None

    valid_us = np.array(
        [
            int(datetime.fromisoformat(str(t).replace("Z", "+00:00")).replace(tzinfo=UTC).timestamp() * 1_000_000)
            for t in tempos_str
        ],
        dtype=np.int64,
    )
    n_t = len(valid_us)
    lead_h = np.round((valid_us // 1_000_000 - init_ts) / 3600.0).astype(np.int16)

    cols: dict[str, object] = {
        "reference_time_utc": pl.Series(np.full(n_t, init_ts * 1_000_000, dtype=np.int64)).cast(
            pl.Datetime("us", "UTC")
        ),
        "created_at_utc": pl.Series(np.full(n_t, avail_ts * 1_000_000, dtype=np.int64)).cast(
            pl.Datetime("us", "UTC")
        ),
        "valid_time_utc": pl.Series(valid_us).cast(pl.Datetime("us", "UTC")),
        "lead_hours": pl.Series(lead_h, dtype=pl.Int16),
        "celula_id": pl.Series([cel.celula_id] * n_t, dtype=pl.String),
        "latitude": pl.Series(np.full(n_t, cel.latitude, dtype=np.float32)),
        "longitude": pl.Series(np.full(n_t, cel.longitude, dtype=np.float32)),
    }

    def _stats(mat: np.ndarray, quantis: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, dict[float, np.ndarray]]:
        med = np.full(n_t, np.nan, dtype=np.float32)
        spr = np.full(n_t, np.nan, dtype=np.float32)
        qs = {q: np.full(n_t, np.nan, dtype=np.float32) for q in quantis}
        for t in range(n_t):
            col = mat[:, t]
            fin = col[np.isfinite(col)]
            if fin.size == 0:
                continue
            med[t] = float(np.mean(fin))
            spr[t] = float(np.std(fin))
            if quantis:
                vals_q = np.percentile(fin, list(quantis))
                for idx_q, q in enumerate(quantis):
                    qs[q][t] = float(vals_q[idx_q])
        return med, spr, qs

    def _prob(mat: np.ndarray, limiar: float) -> np.ndarray:
        out = np.full(n_t, np.nan, dtype=np.float32)
        for t in range(n_t):
            col = mat[:, t]
            fin = col[np.isfinite(col)]
            if fin.size > 0:
                out[t] = float(np.mean(fin >= limiar))
        return out

    mat_p = _extrair_matriz_membros(hourly, "precipitation", n_t)
    if mat_p is not None:
        med, spr, qs = _stats(mat_p, (10.0, 25.0, 50.0, 75.0, 90.0))
        cols["chuva_mm"] = pl.Series(med, dtype=pl.Float32)
        cols["chuva_spread_mm"] = pl.Series(spr, dtype=pl.Float32)
        cols["chuva_p10_mm"] = pl.Series(qs[10.0], dtype=pl.Float32)
        cols["chuva_p25_mm"] = pl.Series(qs[25.0], dtype=pl.Float32)
        cols["chuva_p50_mm"] = pl.Series(qs[50.0], dtype=pl.Float32)
        cols["chuva_p75_mm"] = pl.Series(qs[75.0], dtype=pl.Float32)
        cols["chuva_p90_mm"] = pl.Series(qs[90.0], dtype=pl.Float32)
        cols["prob_chuva_0p2mm"] = pl.Series(_prob(mat_p, 0.2), dtype=pl.Float32)
        cols["prob_chuva_2mm"] = pl.Series(_prob(mat_p, 2.0), dtype=pl.Float32)
        cols["prob_chuva_10mm"] = pl.Series(_prob(mat_p, 10.0), dtype=pl.Float32)
        # Membros brutos arredondados a 0,1 mm para recomputar qualquer acumulado 6h/24h/72h
        arred = np.round(mat_p, 1)
        cols["chuva_membros_mm"] = pl.Series(
            [arred[:, t].tolist() for t in range(n_t)], dtype=pl.List(pl.Float32)
        )

    mat_t = _extrair_matriz_membros(hourly, "temperature_2m", n_t)
    if mat_t is not None:
        med, spr, qs = _stats(mat_t, (10.0, 50.0, 90.0))
        cols["temp_c"] = pl.Series(med, dtype=pl.Float32)
        cols["temp_spread_c"] = pl.Series(spr, dtype=pl.Float32)
        cols["temp_p10_c"] = pl.Series(qs[10.0], dtype=pl.Float32)
        cols["temp_p50_c"] = pl.Series(qs[50.0], dtype=pl.Float32)
        cols["temp_p90_c"] = pl.Series(qs[90.0], dtype=pl.Float32)

    mat_ur = _extrair_matriz_membros(hourly, "relative_humidity_2m", n_t)
    if mat_ur is not None:
        med, spr, _ = _stats(mat_ur, ())
        cols["umidade_relativa_pct"] = pl.Series(med, dtype=pl.Float32)
        cols["umidade_relativa_spread_pct"] = pl.Series(spr, dtype=pl.Float32)

    mat_v = _extrair_matriz_membros(hourly, "wind_speed_10m", n_t)
    if mat_v is not None:
        med, _, qs = _stats(mat_v, (90.0,))
        cols["vento_kmh"] = pl.Series(med, dtype=pl.Float32)
        cols["vento_p90_kmh"] = pl.Series(qs[90.0], dtype=pl.Float32)

    mat_cape = _extrair_matriz_membros(hourly, "cape", n_t)
    if mat_cape is not None:
        med, _, qs = _stats(mat_cape, (50.0, 90.0, 100.0))
        cols["cape_media"] = pl.Series(med, dtype=pl.Float32)
        cols["cape_p50"] = pl.Series(qs[50.0], dtype=pl.Float32)
        cols["cape_p90"] = pl.Series(qs[90.0], dtype=pl.Float32)
        cols["cape_max"] = pl.Series(qs[100.0], dtype=pl.Float32)
        cols["prob_cape_500"] = pl.Series(_prob(mat_cape, 500.0), dtype=pl.Float32)
        cols["prob_cape_1000"] = pl.Series(_prob(mat_cape, 1000.0), dtype=pl.Float32)

    return pl.DataFrame(cols)


async def coletar_modelo_ensemble_api(
    spec: DefinicaoEnsembleApi,
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    url_ensemble_api: str = URL_ENSEMBLE_API_PADRAO,
    token_proxy: str | None = None,
    cf_access_client_id: str | None = None,
    cf_access_client_secret: str | None = None,
    url_base_s3: str = URL_OPENMETEO_S3,
    tamanho_lote: int = 5,
    pausa_entre_lotes_s: float | None = None,
    forecast_days: int = 7,
    atraso_retry_s: float = 0.5,
    atraso_429_s: float = 62.0,
    dormir: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, object]:
    """Coleta micro-lotes espaçados via proxy Zero Trust + Bearer da `vm-servicos` somente quando sair rodada nova."""
    cf_id = (cf_access_client_id or "").strip()
    cf_secret = (cf_access_client_secret or "").strip()
    if bool(cf_id) != bool(cf_secret):
        raise ValueError(
            "Credenciais Cloudflare Access Zero Trust (CF-Access) incompletas: "
            "informe tanto cf_access_client_id quanto cf_access_client_secret."
        )

    pausa_efetiva_s = (
        calcular_pausa_segura_lote_s(spec, tamanho_lote, forecast_days)
        if pausa_entre_lotes_s is None
        else pausa_entre_lotes_s
    )
    url_meta = f"{url_base_s3.rstrip('/')}/data/{spec.s3_meta_id}/static/meta.json"
    headers_api: dict[str, str] = {}
    if (token_proxy or "").strip():
        headers_api["Authorization"] = f"Bearer {token_proxy.strip()}"
    if cf_id and cf_secret:
        headers_api["CF-Access-Client-Id"] = cf_id
        headers_api["CF-Access-Client-Secret"] = cf_secret

    async with httpx.AsyncClient(timeout=45.0, follow_redirects=False) as cli:
        r_meta = await requisitar_com_retry(
            cli, "GET", url_meta, atraso_retry_s=atraso_retry_s, dormir=dormir
        )
        if r_meta.status_code == 404:
            return {"fonte_id": spec.fonte_id, "status": "meta_ausente"}
        r_meta.raise_for_status()
        meta = r_meta.json()

        init_ts = int(meta["last_run_initialisation_time"])
        if init_ts <= ultimo_init_ts:
            return {"fonte_id": spec.fonte_id, "status": "sem_rodada_nova", "init_ts": init_ts}
        avail_ts = int(meta.get("last_run_availability_time", init_ts))

        cels_pub, cels_cal = deduplicar_celulas_grade_regular(
            pontos_publicos, pontos_calibracao, spec.passo_graus, spec.ny_grade, spec.nx_grade
        )
        ref_dt = datetime.fromtimestamp(init_ts, tz=UTC)
        carimbo = ref_dt.strftime("%Y%m%dT%H%M%SZ")
        particao = f"ano={ref_dt.year:04d}/mes={ref_dt.month:02d}/dia={ref_dt.day:02d}"
        vars_csv = ",".join(spec.variaveis)

        chaves_pub: list[str] = []
        fez_requisicao = False
        for escopo, cels in (("publico", cels_pub), ("calibracao", cels_cal)):
            if not cels:
                continue
            dfs: list[pl.DataFrame] = []
            for idx in range(0, len(cels), tamanho_lote):
                if fez_requisicao and pausa_efetiva_s > 0:
                    await dormir(pausa_efetiva_s)
                fez_requisicao = True
                lote = cels[idx : idx + tamanho_lote]
                lats_q = ",".join(f"{c.latitude:.4f}" for c in lote)
                lons_q = ",".join(f"{c.longitude:.4f}" for c in lote)
                url = (
                    f"{url_ensemble_api.rstrip('/')}"
                    f"?latitude={lats_q}&longitude={lons_q}&models={spec.modelo_api}"
                    f"&hourly={vars_csv}&forecast_days={forecast_days}&timezone=GMT"
                )
                resp = await requisitar_com_retry(
                    cli,
                    "GET",
                    url,
                    headers=headers_api,
                    atraso_retry_s=atraso_retry_s,
                    atraso_429_s=atraso_429_s,
                    dormir=dormir,
                )
                if resp.status_code == 429:
                    motivo = extrair_motivo_erro_http(resp)
                    raise RuntimeError(
                        f"Open-Meteo HTTP 429 em {spec.fonte_id}: {motivo or 'limite de taxa excedido'}"
                    )
                resp.raise_for_status()
                corpo = resp.json()
                itens = corpo if isinstance(corpo, list) else [corpo]
                for cel, item in zip(lote, itens, strict=True):
                    df_c = _resumir_celula_ensemble_api(cel, item, init_ts, avail_ts)
                    if df_c is not None:
                        dfs.append(df_c)

            if not dfs:
                continue
            df_out = pl.concat(dfs, how="vertical")
            buf = io.BytesIO()
            df_out.write_parquet(buf, compression="zstd", compression_level=5)
            prefixo = "v2/previsoes/ensembles" if escopo == "publico" else "v2/calibracao/previsoes/ensembles"
            chave = f"{prefixo}/{particao}/{spec.fonte_id}_{carimbo}.parquet"
            cliente_r2.publicar_objeto(chave, buf.getvalue(), content_type="application/vnd.apache.parquet")
            chaves_pub.append(chave)

    return {
        "fonte_id": spec.fonte_id,
        "status": "ok",
        "init_ts": init_ts,
        "chaves": chaves_pub,
    }
