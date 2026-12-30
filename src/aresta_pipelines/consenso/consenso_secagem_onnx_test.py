# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do Consenso de Secagem 7d v1 (`MLP Wide & Deep ONNX`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.consenso.consenso_secagem_onnx import (
    exportar_consenso_secagem_para_onnx,
    forward_consenso_secagem_numpy,
    prever_consenso_secagem_onnx,
    treinar_consenso_secagem_numpy,
)
from aresta_pipelines.consenso.pilares_canonicos import COLUNAS_SECAGEM_86, IDX_COLUNAS_SECAGEM_POR_PILAR
from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import auditar_artefato_onnx


def _dataset_sintetico_secagem(n: int = 240) -> tuple[np.ndarray, np.ndarray, np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(77)
    X = np.zeros((n, len(COLUNAS_SECAGEM_86)), dtype=np.float32)
    idx_col = {c: i for i, c in enumerate(COLUNAS_SECAGEM_86)}

    t_base = rng.uniform(12.0, 32.0, size=n).astype(np.float32)
    td_base = (t_base - rng.uniform(1.0, 12.0, size=n)).astype(np.float32)
    w_base = rng.uniform(0.5, 8.0, size=n).astype(np.float32)
    toa = np.where(np.arange(n) % 2 == 0, rng.uniform(400.0, 1100.0, size=n), 0.0).astype(np.float32)
    rad_base = (toa * rng.uniform(0.3, 0.85, size=n)).astype(np.float32)
    dz = rng.uniform(-0.3, 0.5, size=n).astype(np.float32)

    for c_dz in ("dz_ifs_km", "dz_icon_km", "dz_gfs_km", "dz_025_km", "dz_ukmo_km"):
        X[:, idx_col[c_dz]] = dz
    X[:, idx_col["alt_km"]] = 0.9
    X[:, idx_col["rad_toa_3h"]] = toa
    X[:, idx_col["hor_dias"]] = rng.integers(0, 7, size=n).astype(np.float32)
    X[:, idx_col["lead_efetivo_h"]] = X[:, idx_col["hor_dias"]] * 24.0 + 12.0

    for c, j in idx_col.items():
        if c.endswith("_t"):
            X[:, j] = t_base + 6.5 * dz + rng.normal(0.0, 0.6, size=n).astype(np.float32)
        elif c.endswith("_td"):
            X[:, j] = td_base + 3.2 * dz + rng.normal(0.0, 0.6, size=n).astype(np.float32)
        elif c.endswith("_w"):
            X[:, j] = np.clip(w_base + rng.normal(0.0, 0.5, size=n), 0.0, None).astype(np.float32)
        elif c.endswith("_rad"):
            X[:, j] = np.clip(rad_base + rng.normal(0.0, 30.0, size=n), 0.0, None).astype(np.float32)
        elif c.endswith("_cld"):
            X[:, j] = rng.uniform(0.0, 100.0, size=n).astype(np.float32)
        elif c.endswith("_pr"):
            X[:, j] = rng.exponential(1.0, size=n).astype(np.float32)
        elif c.endswith("_tspr"):
            X[:, j] = rng.uniform(0.2, 2.0, size=n).astype(np.float32)

    # Simular NaN natural em UKMO (>54 h) e AICON
    X[np.ix_(X[:, idx_col["hor_dias"]] >= 3, IDX_COLUNAS_SECAGEM_POR_PILAR["ukmo"])] = np.nan

    Y = np.column_stack([t_base, td_base, w_base, rad_base]).astype(np.float32)
    M = np.ones_like(Y, dtype=np.float32)
    M[toa <= 0.0, 3] = 0.0
    df = pl.DataFrame({c: X[:, i] for i, c in enumerate(COLUNAS_SECAGEM_86)})
    return X, Y, M, df


def test_consenso_secagem_onnx_respeita_invariantes_fisicos_paridade_e_queda_wn3_e_100pct_nan(tmp_path: Path):
    X, Y, M, df = _dataset_sintetico_secagem()
    pesos = treinar_consenso_secagem_numpy(X[:180], Y[:180], M[:180], dim_oculta=24, epocas=12, semente=42)

    caminho = exportar_consenso_secagem_para_onnx(pesos, tmp_path / "consenso_secagem_v1_mlp_onnx.onnx")
    X_va = X[180:].copy()
    X_wn3_nan = X_va.copy()
    X_wn3_nan[:, IDX_COLUNAS_SECAGEM_POR_PILAR["wn3"]] = np.nan
    X_tudo_nan = X_va[:4].copy()
    X_tudo_nan[:, :71] = np.nan
    X_aud = np.vstack([X_va[:16], X_wn3_nan[:16], X_tudo_nan])

    audit = auditar_artefato_onnx(caminho, X_aud, forward_consenso_secagem_numpy(X_aud, pesos), tolerancia=1e-4)
    assert audit.contem_isnan is True and audit.total_nao_finitos == 0

    srv_sentry = ServidorHttpFake()
    srv_sentry.registrar("/api/99/envelope/", b'{"id":"ok"}', "application/json")
    with srv_sentry:
        host_porta = srv_sentry.url_base.removeprefix("http://")
        dsn_fake = f"http://chave@{host_porta}/99"

        df_ok = df.slice(180, 20)
        out_ok = prever_consenso_secagem_onnx(df_ok, caminho, dsn_sentry=dsn_fake)
        assert (out_ok["modo_consenso"] == "mlp_onnx_v1_completo").all()
        assert len(srv_sentry.requisicoes) == 0
        assert (out_ok["ponto_orvalho_c"] <= out_ok["temp_c"] + 1e-5).all()
        assert (out_ok["vento_ms"] >= 0.0).all()
        assert (out_ok["radiacao_3h_wm2"] >= 0.0).all()
        assert (out_ok["radiacao_3h_wm2"] <= df_ok["rad_toa_3h"] + 1e-4).all()
        assert ((out_ok["umidade_rel_pct"] >= 0.0) & (out_ok["umidade_rel_pct"] <= 100.0)).all()
        assert (out_ok["vpd_kpa"] >= 0.0).all()

        # Queda total do WeatherNext 3 no mesmo arquivo .onnx -> alerta Sentry + invariantes preservados
        df_sem_wn3 = df_ok.with_columns(
            [pl.lit(None, dtype=pl.Float32).alias(COLUNAS_SECAGEM_86[i]) for i in IDX_COLUNAS_SECAGEM_POR_PILAR["wn3"]]
        )
        out_sem = prever_consenso_secagem_onnx(df_sem_wn3, caminho, dsn_sentry=dsn_fake)
        assert (out_sem["modo_consenso"] == "mlp_onnx_v1_sem_wn3").all()
        assert (out_sem["ponto_orvalho_c"] <= out_sem["temp_c"] + 1e-5).all()
        assert (out_sem["vento_ms"] >= 0.0).all()
        assert len(srv_sentry.corpos_post) == 1
        assert b"consenso_secagem_wn3_ausente" in srv_sentry.corpos_post[0][1]
