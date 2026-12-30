# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Resumo estatístico canônico de ensembles meteorológicos e publicação Parquet no R2 v2.

Centraliza a conversão de matrizes `(M, T, C)` (membros × passos temporais × células) no schema
Parquet canônico do Data Lake v2 (`v2/previsoes/ensembles/` e `v2/calibracao/previsoes/ensembles/`),
preservando membros brutos de precipitação arredondados a `0,1 mm`, quantis, spreads e
probabilidades de excedência por limiar.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime

import numpy as np
import polars as pl

from aresta_pipelines.producao.pontos_producao import CelulaProducao
from aresta_pipelines.producao.r2_sigv4 import InterfaceClienteR2


def _estatisticas_membros(
    mat_mtc: np.ndarray,
    quantis: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, dict[float, np.ndarray]]:
    """Calcula média, desvio-padrão e quantis ao longo do eixo 0 (`M`) sem warnings em fatias NaN."""
    _, n_t, n_c = mat_mtc.shape
    med = np.full((n_c, n_t), np.nan, dtype=np.float32)
    spr = np.full((n_c, n_t), np.nan, dtype=np.float32)
    qs = {q: np.full((n_c, n_t), np.nan, dtype=np.float32) for q in quantis}
    for c in range(n_c):
        for t in range(n_t):
            col = mat_mtc[:, t, c]
            fin = col[np.isfinite(col)]
            if fin.size == 0:
                continue
            med[c, t] = float(np.mean(fin))
            spr[c, t] = float(np.std(fin))
            if quantis:
                vals_q = np.percentile(fin, list(quantis))
                for idx_q, q in enumerate(quantis):
                    qs[q][c, t] = float(vals_q[idx_q])
    return med, spr, qs


def _probabilidade_limiar(mat_mtc: np.ndarray, limiar: float) -> np.ndarray:
    """Calcula a fração de membros finitos `>= limiar` no formato `(C, T)` float32."""
    _, n_t, n_c = mat_mtc.shape
    out = np.full((n_c, n_t), np.nan, dtype=np.float32)
    for c in range(n_c):
        for t in range(n_t):
            col = mat_mtc[:, t, c]
            fin = col[np.isfinite(col)]
            if fin.size > 0:
                out[c, t] = float(np.mean(fin >= limiar))
    return out


def _achatar(mat_ct: np.ndarray) -> pl.Series:
    return pl.Series(np.ascontiguousarray(mat_ct).ravel(), dtype=pl.Float32)


def montar_dataframe_resumo_ensemble(
    celulas: list[CelulaProducao],
    init_ts: int,
    avail_ts: int,
    valid_s: np.ndarray,
    chuva_mm: np.ndarray | None = None,
    temp_c: np.ndarray | None = None,
    ponto_orvalho_c: np.ndarray | None = None,
    umidade_relativa_pct: np.ndarray | None = None,
    vento_kmh: np.ndarray | None = None,
    radiacao_solar_wm2: np.ndarray | None = None,
    cape_jkg: np.ndarray | None = None,
) -> pl.DataFrame:
    """Constrói o DataFrame canônico de ensemble (ordenado por célula × tempo UTC)."""
    n_c = len(celulas)
    n_t = len(valid_s)
    total = n_c * n_t
    lead_h = np.round((valid_s - init_ts) / 3600.0).astype(np.int16)

    cols: dict[str, object] = {
        "reference_time_utc": pl.Series(np.full(total, init_ts * 1_000_000, dtype=np.int64)).cast(
            pl.Datetime("us", "UTC")
        ),
        "created_at_utc": pl.Series(np.full(total, avail_ts * 1_000_000, dtype=np.int64)).cast(
            pl.Datetime("us", "UTC")
        ),
        "valid_time_utc": pl.Series(np.tile(valid_s * 1_000_000, n_c)).cast(
            pl.Datetime("us", "UTC")
        ),
        "lead_hours": pl.Series(np.tile(lead_h, n_c), dtype=pl.Int16),
        "celula_id": pl.Series(np.repeat([c.celula_id for c in celulas], n_t), dtype=pl.String),
        "latitude": pl.Series(np.repeat([c.latitude for c in celulas], n_t), dtype=pl.Float32),
        "longitude": pl.Series(np.repeat([c.longitude for c in celulas], n_t), dtype=pl.Float32),
    }

    if chuva_mm is not None:
        med, spr, qs = _estatisticas_membros(chuva_mm, (10.0, 25.0, 50.0, 75.0, 90.0))
        cols["chuva_mm"] = _achatar(med)
        cols["chuva_spread_mm"] = _achatar(spr)
        cols["chuva_p10_mm"] = _achatar(qs[10.0])
        cols["chuva_p25_mm"] = _achatar(qs[25.0])
        cols["chuva_p50_mm"] = _achatar(qs[50.0])
        cols["chuva_p75_mm"] = _achatar(qs[75.0])
        cols["chuva_p90_mm"] = _achatar(qs[90.0])
        cols["prob_chuva_0p2mm"] = _achatar(_probabilidade_limiar(chuva_mm, 0.2))
        cols["prob_chuva_2mm"] = _achatar(_probabilidade_limiar(chuva_mm, 2.0))
        cols["prob_chuva_10mm"] = _achatar(_probabilidade_limiar(chuva_mm, 10.0))
        arred = np.round(chuva_mm, 1).astype(np.float32)
        cols["chuva_membros_mm"] = pl.Series(
            [arred[:, t, c].tolist() for c in range(n_c) for t in range(n_t)],
            dtype=pl.List(pl.Float32),
        )

    if temp_c is not None:
        med, spr, qs = _estatisticas_membros(temp_c, (10.0, 50.0, 90.0))
        cols["temp_c"] = _achatar(med)
        cols["temp_spread_c"] = _achatar(spr)
        cols["temp_p10_c"] = _achatar(qs[10.0])
        cols["temp_p50_c"] = _achatar(qs[50.0])
        cols["temp_p90_c"] = _achatar(qs[90.0])

    if ponto_orvalho_c is not None:
        med, spr, _ = _estatisticas_membros(ponto_orvalho_c, ())
        cols["ponto_orvalho_c"] = _achatar(med)
        cols["ponto_orvalho_spread_c"] = _achatar(spr)

    if umidade_relativa_pct is not None:
        med, spr, _ = _estatisticas_membros(umidade_relativa_pct, ())
        cols["umidade_relativa_pct"] = _achatar(med)
        cols["umidade_relativa_spread_pct"] = _achatar(spr)

    if vento_kmh is not None:
        med, _, qs = _estatisticas_membros(vento_kmh, (90.0,))
        cols["vento_kmh"] = _achatar(med)
        cols["vento_p90_kmh"] = _achatar(qs[90.0])

    if radiacao_solar_wm2 is not None:
        med, _, _ = _estatisticas_membros(radiacao_solar_wm2, ())
        cols["radiacao_solar_wm2"] = _achatar(med)

    if cape_jkg is not None:
        med, _, qs = _estatisticas_membros(cape_jkg, (50.0, 90.0, 100.0))
        cols["cape_media"] = _achatar(med)
        cols["cape_p50"] = _achatar(qs[50.0])
        cols["cape_p90"] = _achatar(qs[90.0])
        cols["cape_max"] = _achatar(qs[100.0])
        cols["prob_cape_500"] = _achatar(_probabilidade_limiar(cape_jkg, 500.0))
        cols["prob_cape_1000"] = _achatar(_probabilidade_limiar(cape_jkg, 1000.0))

    return pl.DataFrame(cols)


def publicar_parquets_ensemble_r2(
    fonte_id: str,
    cels_pub: list[CelulaProducao],
    cels_cal: list[CelulaProducao],
    init_ts: int,
    avail_ts: int,
    valid_s: np.ndarray,
    cliente_r2: InterfaceClienteR2,
    chuva_mm: np.ndarray | None = None,
    temp_c: np.ndarray | None = None,
    ponto_orvalho_c: np.ndarray | None = None,
    umidade_relativa_pct: np.ndarray | None = None,
    vento_kmh: np.ndarray | None = None,
    radiacao_solar_wm2: np.ndarray | None = None,
    cape_jkg: np.ndarray | None = None,
) -> list[str]:
    """Separa matrizes `(M, T, C_pub + C_cal)` por escopo e publica Parquets `zstd` no R2 v2."""
    ref_dt = datetime.fromtimestamp(init_ts, tz=UTC)
    carimbo = ref_dt.strftime("%Y%m%dT%H%M%SZ")
    particao = f"ano={ref_dt.year:04d}/mes={ref_dt.month:02d}/dia={ref_dt.day:02d}"
    chaves: list[str] = []

    def _fatiar(mat: np.ndarray | None, ini: int, fim: int) -> np.ndarray | None:
        return None if mat is None else mat[:, :, ini:fim]

    for escopo, ini, cels in (("publico", 0, cels_pub), ("calibracao", len(cels_pub), cels_cal)):
        if not cels:
            continue
        fim = ini + len(cels)
        df = montar_dataframe_resumo_ensemble(
            celulas=cels,
            init_ts=init_ts,
            avail_ts=avail_ts,
            valid_s=valid_s,
            chuva_mm=_fatiar(chuva_mm, ini, fim),
            temp_c=_fatiar(temp_c, ini, fim),
            ponto_orvalho_c=_fatiar(ponto_orvalho_c, ini, fim),
            umidade_relativa_pct=_fatiar(umidade_relativa_pct, ini, fim),
            vento_kmh=_fatiar(vento_kmh, ini, fim),
            radiacao_solar_wm2=_fatiar(radiacao_solar_wm2, ini, fim),
            cape_jkg=_fatiar(cape_jkg, ini, fim),
        )
        buf = io.BytesIO()
        df.write_parquet(buf, compression="zstd", compression_level=5)
        prefixo = "v2/previsoes/ensembles" if escopo == "publico" else "v2/calibracao/previsoes/ensembles"
        chave = f"{prefixo}/{particao}/{fonte_id}_{carimbo}.parquet"
        cliente_r2.publicar_objeto(chave, buf.getvalue(), content_type="application/vnd.apache.parquet")
        chaves.append(chave)
    return chaves
