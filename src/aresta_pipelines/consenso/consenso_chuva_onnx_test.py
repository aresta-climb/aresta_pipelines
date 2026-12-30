# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do Consenso de Chuva 7d v1 (`6 h` e `24 h BRT` em ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.consenso.consenso_chuva_onnx import (
    exportar_consenso_chuva_para_onnx,
    forward_consenso_chuva_numpy,
    prever_consenso_chuva_onnx,
    treinar_consenso_chuva_numpy,
)
from aresta_pipelines.consenso.pilares_canonicos import (
    COLUNAS_CHUVA_6H_107,
    COLUNAS_CHUVA_24H_86,
    IDX_COLUNAS_CHUVA_POR_PILAR,
    SINAIS_PRECIPITACAO_13,
)
from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import auditar_artefato_onnx


def _dataset_sintetico_chuva(escala: str, n: int = 240) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(55 if escala == "6h" else 66)
    colunas = COLUNAS_CHUVA_6H_107 if escala == "6h" else COLUNAS_CHUVA_24H_86
    idx_col = {c: i for i, c in enumerate(colunas)}
    X = np.zeros((n, len(colunas)), dtype=np.float32)

    chove = rng.random(n) < 0.45
    y = np.where(chove, rng.exponential(8.0, size=n) + 0.3, 0.0).astype(np.float32)

    for c in SINAIS_PRECIPITACAO_13:
        X[:, idx_col[c]] = np.clip(y * rng.uniform(0.75, 1.15, size=n) + rng.normal(0.0, 0.5, size=n), 0.0, None)
    for c, j in idx_col.items():
        if c in SINAIS_PRECIPITACAO_13:
            continue
        if "p02" in c or c.endswith(("_p2", "_p2_max", "_p2_union")):
            X[:, j] = np.clip((y >= 2.0).astype(np.float32) * 0.8 + rng.uniform(0.0, 0.2, size=n), 0.0, 1.0)
        elif "p10" in c:
            X[:, j] = np.clip((y >= 10.0).astype(np.float32) * 0.7 + rng.uniform(0.0, 0.1, size=n), 0.0, 1.0)
        elif c.endswith("pressao_hpa"):
            X[:, j] = 1013.0
        elif c.endswith("_pct"):
            X[:, j] = np.where(chove, 80.0, 25.0)
        elif c == "macro_SE":
            X[:, j] = 1.0
        elif c == "latitude":
            X[:, j] = -20.0
        elif c == "longitude":
            X[:, j] = -44.0
        elif c == "n_blocos":
            X[:, j] = 4.0

    # Simular NaN natural em ukmo
    X[::3, IDX_COLUNAS_CHUVA_POR_PILAR[escala]["ukmo"]] = np.nan
    df = pl.DataFrame({c: X[:, i] for i, c in enumerate(colunas)})
    return X, y, df


@pytest.mark.parametrize("escala", ["6h", "24h"])
def test_consenso_chuva_onnx_treina_exporta_audita_e_resiste_a_queda_wn3_com_alerta_sentry(
    escala: str, tmp_path: Path
):
    X, y, df = _dataset_sintetico_chuva(escala)
    pesos = treinar_consenso_chuva_numpy(
        X[:180], y[:180], X[180:], y[180:], escala=escala, dim_oculta=24, epocas=12, semente=42
    )
    caminho = exportar_consenso_chuva_para_onnx(pesos, tmp_path / f"consenso_chuva_{escala}_v1_mlp_onnx.onnx")

    X_va = X[180:].copy()
    X_wn3_nan = X_va.copy()
    X_wn3_nan[:, IDX_COLUNAS_CHUVA_POR_PILAR[escala]["wn3"]] = np.nan
    X_aud = np.vstack([X_va[:16], X_wn3_nan[:16]])

    audit = auditar_artefato_onnx(caminho, X_aud, forward_consenso_chuva_numpy(X_aud, pesos), tolerancia=1e-4)
    assert audit.contem_isnan is True and audit.total_nao_finitos == 0

    srv_sentry = ServidorHttpFake()
    srv_sentry.registrar("/api/99/envelope/", b'{"id":"ok"}', "application/json")
    with srv_sentry:
        host_porta = srv_sentry.url_base.removeprefix("http://")
        dsn_fake = f"http://chave@{host_porta}/99"

        df_ok = df.slice(180, 20)
        out_ok = prever_consenso_chuva_onnx(df_ok, caminho, escala=escala, dsn_sentry=dsn_fake)
        assert (out_ok["modo_consenso"] == "mlp_onnx_v1_completo").all()
        assert (out_ok["chuva_mm"] >= 0.0).all()
        assert (out_ok["prob_chuva_0p2mm"] >= out_ok["prob_chuva_2mm"]).all()
        assert (out_ok["prob_chuva_2mm"] >= out_ok["prob_chuva_10mm"]).all()
        assert len(srv_sentry.requisicoes) == 0

        colunas = COLUNAS_CHUVA_6H_107 if escala == "6h" else COLUNAS_CHUVA_24H_86
        df_sem = df_ok.with_columns(
            [pl.lit(None, dtype=pl.Float32).alias(colunas[i]) for i in IDX_COLUNAS_CHUVA_POR_PILAR[escala]["wn3"]]
        )
        out_sem = prever_consenso_chuva_onnx(df_sem, caminho, escala=escala, dsn_sentry=dsn_fake)
        assert (out_sem["modo_consenso"] == "mlp_onnx_v1_sem_wn3").all()
        assert (out_sem["chuva_mm"] >= 0.0).all()
        assert (out_sem["prob_chuva_0p2mm"] >= out_sem["prob_chuva_2mm"]).all()
        assert (out_sem["prob_chuva_2mm"] >= out_sem["prob_chuva_10mm"]).all()
        assert len(srv_sentry.corpos_post) == 1
        assert f"consenso_chuva_{escala}_wn3_ausente".encode() in srv_sentry.corpos_post[0][1]

    with pytest.raises(ValueError, match="Escala inválida"):
        prever_consenso_chuva_onnx(df.head(2), caminho, escala="12h")
