# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais da fusão areal v2 (`MLP Residual Multi-Head ONNX` unificada)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake
from aresta_pipelines.observacoes.fusao_areal_5fold import (
    COLUNAS_FEATURES_FUSAO_V2,
    extrair_matriz_features_fusao_v2,
    prever_fusao_operacional_onnx,
    treinar_fusao_areal_v2_5fold,
)


def _dataset_sintetico_v2(n_blocos: int = 10, linhas_por_bloco: int = 20) -> pl.DataFrame:
    rng = np.random.default_rng(123)
    inicio = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    linhas = []
    for b in range(n_blocos):
        lat = -20.0 - b * 0.7
        lon = -44.0 - (b % 3) * 0.7
        uf = ("MG", "AM", "BA", "GO", "RS")[b % 5]
        for i in range(linhas_por_bloco):
            chove = rng.random() < 0.45
            obs = float(rng.exponential(8.0) + 0.3) if chove else 0.0
            merge = max(0.0, obs * 0.8 + float(rng.normal(0.0, 0.3))) if chove else 0.0
            pardig = max(0.0, obs * 0.95 + float(rng.normal(0.0, 0.5))) if chove else 0.0
            imerg = max(0.0, obs * 0.9 + float(rng.normal(0.0, 0.6))) if chove else 0.0
            glm = float(rng.poisson(4)) if obs >= 5.0 else 0.0
            linhas.append(
                {
                    "uf": uf,
                    "latitude": lat,
                    "longitude": lon,
                    "bloco_6h_utc": inicio + timedelta(hours=12 * i),
                    "hora_utc_int": (i * 6) % 24,
                    "merge_mm": None if (i == 0 and b == 0) else merge,
                    "merge_lag1_mm": None if i == 0 else merge * 0.3,
                    "pardig_mm": pardig,
                    "pardig_lag1_mm": None if i == 0 else pardig * 0.3,
                    "imerg_mm": imerg,
                    "imerg_lag1_mm": imerg * 0.3,
                    "imerg_qualidade": 0.9,
                    "glm_flashes_25km": glm,
                    "glm_lag1_25km": glm * 0.2,
                    "chuva_obs_mm": obs,
                }
            )
    return pl.DataFrame(linhas)


def test_extracao_de_features_v2_preserva_nan_autentico_e_18_canais_canonicos():
    df = _dataset_sintetico_v2(n_blocos=2, linhas_por_bloco=4)
    X = extrair_matriz_features_fusao_v2(df)
    assert len(COLUNAS_FEATURES_FUSAO_V2) == 18
    assert X.shape == (df.height, 18)
    assert X.dtype == np.float32
    assert np.isnan(X[0, 0])  # merge_mm nulo preservado como NaN (nunca 0.0!)
    assert np.isnan(X[0, 1])  # merge_lag1_mm nulo preservado como NaN
    assert np.all(np.isfinite(X[:, 9:]))  # contexto espaço-temporal sempre finito
    assert np.allclose(X[:, 13:18].sum(axis=1), 1.0)  # one-hot macro-região


def test_fusao_areal_v2_mlp_onnx_5fold_produz_oof_calibrado_resiliente_a_nan_e_alerta_sentry(tmp_path: Path):
    df = _dataset_sintetico_v2(n_blocos=10, linhas_por_bloco=24)

    res = treinar_fusao_areal_v2_5fold(
        df,
        dir_modelos=tmp_path / "modelos",
        n_splits=5,
        dim_oculta=24,
        epocas=14,
        semente=42,
    )

    oof = res["oof_completo"]
    assert oof.height == df.height
    assert {"chuva_mm", "prob_chuva_0p2mm", "prob_chuva_2mm", "prob_chuva_10mm", "modo_fusao"} <= set(oof.columns)
    assert (oof["chuva_mm"] >= 0.0).all()
    assert (oof["prob_chuva_0p2mm"] >= oof["prob_chuva_2mm"]).all()
    assert (oof["prob_chuva_2mm"] >= oof["prob_chuva_10mm"]).all()
    assert (oof["modo_fusao"] == "mlp_residual_onnx_v2").all()

    caminho_onnx = Path(res["caminho_onnx"])
    assert caminho_onnx.exists()
    assert res["auditoria_onnx"]["contem_isnan"] is True
    assert res["auditoria_onnx"]["erro_max_paridade"] < 1e-4
    assert res["metricas_oof"]["completo"]["correlacao_r"] > 0.70
    assert res["metricas_oof"]["sem_merge"]["correlacao_r"] > 0.55
    assert res["metricas_oof"]["espaco_temporal"]["correlacao_r"] > 0.55

    # Inferência operacional no MESMO arquivo .onnx: modo normal, MERGE=NaN (com alerta Sentry) e PARDIG=NaN
    srv_sentry = ServidorHttpFake()
    srv_sentry.registrar("/api/99/envelope/", b'{"id":"ok"}', "application/json")
    with srv_sentry:
        host_porta = srv_sentry.url_base.removeprefix("http://")
        dsn_fake = f"http://chave@{host_porta}/99"

        lote_ok = df.filter(pl.col("merge_mm").is_not_null()).head(6)
        prev_ok = prever_fusao_operacional_onnx(lote_ok, caminho_onnx=caminho_onnx, dsn_sentry=dsn_fake)
        assert (prev_ok["modo_fusao"] == "mlp_residual_onnx_v2").all()
        assert len(srv_sentry.requisicoes) == 0

        lote_sem_merge = lote_ok.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("merge_mm"),
            pl.lit(None, dtype=pl.Float64).alias("merge_lag1_mm"),
        )
        prev_sem_merge = prever_fusao_operacional_onnx(
            lote_sem_merge, caminho_onnx=caminho_onnx, dsn_sentry=dsn_fake
        )
        assert (prev_sem_merge["modo_fusao"] == "mlp_onnx_v2_sem_merge").all()
        assert (prev_sem_merge["chuva_mm"] >= 0.0).all()
        assert (prev_sem_merge["prob_chuva_0p2mm"] >= prev_sem_merge["prob_chuva_2mm"]).all()
        assert (prev_sem_merge["prob_chuva_2mm"] >= prev_sem_merge["prob_chuva_10mm"]).all()
        assert len(srv_sentry.corpos_post) == 1
        assert b"fallback_merge_ausente_onnx_v2" in srv_sentry.corpos_post[0][1]

        lote_sem_pardig = lote_ok.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("pardig_mm"),
            pl.lit(None, dtype=pl.Float64).alias("pardig_lag1_mm"),
        )
        prev_sem_pardig = prever_fusao_operacional_onnx(
            lote_sem_pardig, caminho_onnx=caminho_onnx, dsn_sentry=dsn_fake
        )
        assert (prev_sem_pardig["modo_fusao"] == "mlp_residual_onnx_v2").all()
        assert np.all(np.isfinite(prev_sem_pardig["chuva_mm"].to_numpy()))
