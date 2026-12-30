# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD, zero mocks) da MLP Wide & Deep Multi-Head ONNX v2 de Raios."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import auditar_artefato_onnx
from aresta_pipelines.raios.features_raios_7d import (
    COLUNAS_FEATURES_RAIOS_7D_V2,
    IDX_CAPE_RAIOS_V2,
    IDX_FONTES_RAIOS_V2,
    IDX_PREC_RAIOS_V2,
)
from aresta_pipelines.raios.modelo_mlp_onnx import (
    exportar_mlp_raios_v2_para_onnx,
    forward_mlp_raios_v2_numpy,
    prever_raios_operacional_onnx,
    treinar_mlp_raios_v2_numpy,
)


def _dados_sinteticos_raios_v2(n: int = 240, semente: int = 7) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(semente)
    X = rng.normal(0.0, 1.0, size=(n, len(COLUNAS_FEATURES_RAIOS_7D_V2))).astype(np.float32)
    sinal = rng.normal(0.0, 1.2, size=n).astype(np.float32)

    for idx in IDX_PREC_RAIOS_V2:
        X[:, idx] = np.clip(np.exp(sinal + rng.normal(0.0, 0.4, size=n)) - 0.5, 0.0, 80.0).astype(np.float32)
    for idx in IDX_CAPE_RAIOS_V2:
        X[:, idx] = np.clip(np.exp(sinal + 4.5 + rng.normal(0.0, 0.5, size=n)), 0.0, 4000.0).astype(np.float32)
    X[::4, IDX_FONTES_RAIOS_V2["ukmo"]] = np.nan

    y0 = (sinal > 0.3).astype(np.float32)
    y1 = (sinal > 0.9).astype(np.float32)
    y2 = (sinal > 0.7).astype(np.float32)
    y = np.column_stack([y0, y1, y2]).astype(np.float32)
    df = pl.DataFrame({c: X[:, i] for i, c in enumerate(COLUNAS_FEATURES_RAIOS_7D_V2)})
    return X, y, df


def test_raios_v2_onnx_garante_invariantes_inclusao_resiliencia_wn3_nan_e_alerta_sentry(tmp_path: Path):
    X, y, df = _dados_sinteticos_raios_v2(n=240)
    pesos = treinar_mlp_raios_v2_numpy(
        X[:180], y[:180], X[180:], y[180:], dim_oculta=24, epocas=8, tamanho_lote=64, semente=42
    )
    assert pesos.temp_com_wn3.shape == (3,) and pesos.temp_sem_wn3.shape == (3,)
    assert np.all(pesos.temp_com_wn3 > 0.0) and np.all(pesos.temp_sem_wn3 > 0.0)

    arq_onnx = exportar_mlp_raios_v2_para_onnx(pesos, tmp_path / "mlp_raios_multihead_7d_v2.onnx")

    # Cenários de auditoria: completo + WN3=NaN + 100% NaN absoluto
    X_va = X[180:].copy()
    X_sem_wn3 = X_va.copy()
    X_sem_wn3[:, IDX_FONTES_RAIOS_V2["wn3"]] = np.nan
    X_tudo_nan = np.full((4, len(COLUNAS_FEATURES_RAIOS_7D_V2)), np.nan, dtype=np.float32)
    X_aud = np.vstack([X_va[:16], X_sem_wn3[:16], X_tudo_nan])

    probs_ref = forward_mlp_raios_v2_numpy(X_aud, pesos)
    audit = auditar_artefato_onnx(arq_onnx, X_aud, probs_ref, tolerancia=1e-4)
    assert audit.contem_isnan is True and audit.total_nao_finitos == 0
    # Invariantes físicos estruturais garantidos no grafo: p15 <= p25 e p10 <= p25
    assert np.all(probs_ref[:, 1] <= probs_ref[:, 0] + 1e-6)
    assert np.all(probs_ref[:, 2] <= probs_ref[:, 0] + 1e-6)

    srv_sentry = ServidorHttpFake()
    srv_sentry.registrar("/api/99/envelope/", b'{"id":"ok"}', "application/json")
    with srv_sentry:
        host_porta = srv_sentry.url_base.removeprefix("http://")
        dsn_fake = f"http://chave@{host_porta}/99"

        df_ok = df.slice(180, 12)
        out_ok = prever_raios_operacional_onnx(df_ok, arq_onnx, dsn_sentry=dsn_fake)
        assert (out_ok["modo_previsao"] == "mlp_onnx_v2_completo").all()
        assert (out_ok["prob_raio_15km_n2"] <= out_ok["prob_raio_25km_n2"] + 1e-6).all()
        assert (out_ok["prob_tempestade_forte_25km_n10"] <= out_ok["prob_raio_25km_n2"] + 1e-6).all()
        assert len(srv_sentry.requisicoes) == 0

        df_sem = df_ok.with_columns(
            [pl.lit(None, dtype=pl.Float32).alias(COLUNAS_FEATURES_RAIOS_7D_V2[i]) for i in IDX_FONTES_RAIOS_V2["wn3"]]
        )
        out_sem = prever_raios_operacional_onnx(df_sem, arq_onnx, dsn_sentry=dsn_fake)
        assert (out_sem["modo_previsao"] == "mlp_onnx_v2_sem_wn3").all()
        assert (out_sem["prob_raio_15km_n2"] <= out_sem["prob_raio_25km_n2"] + 1e-6).all()
        assert (out_sem["prob_tempestade_forte_25km_n10"] <= out_sem["prob_raio_25km_n2"] + 1e-6).all()
        assert len(srv_sentry.corpos_post) == 1
        assert b"previsao_raios_v2_wn3_ausente" in srv_sentry.corpos_post[0][1]
