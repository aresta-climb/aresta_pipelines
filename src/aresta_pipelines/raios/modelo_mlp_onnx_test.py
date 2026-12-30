# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD, zero mocks) da MLP Residual Multi-Head ONNX com Temperature Scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aresta_pipelines.raios.modelo_mlp_onnx import (
    ajustar_preprocessamento,
    ajustar_temperatura_logits,
    exportar_mlp_raios_para_onnx,
    forward_mlp_numpy,
    inferir_mlp_raios_onnx,
    treinar_mlp_multihead_numpy,
)


def _gerar_dados_sinteticos_raios(n: int = 240, n_feats: int = 8, semente: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(semente)
    X = rng.normal(0.0, 1.0, size=(n, n_feats)).astype(np.float32)
    X[:, 0] = np.exp(X[:, 0])  # feature positiva tipo CAPE/chuva para log1p
    X[:, 1] = np.abs(X[:, 1]) * 10.0
    # Injeta 15% de NaN em colunas opcionais simulando UKMO/ARPEGE após 54h/102h
    mascara_nan = rng.random(size=(n, n_feats)) < 0.15
    X[mascara_nan] = np.nan

    sinal = np.nan_to_num(np.log1p(np.clip(X[:, 0], 0.0, None)), nan=0.5) + 0.8 * np.nan_to_num(X[:, 2], nan=0.0)
    y0 = (sinal > 0.7).astype(np.float32)  # 25 km N>=2
    y1 = (sinal > 1.2).astype(np.float32)  # 15 km N>=2
    y2 = (sinal > 1.0).astype(np.float32)  # 25 km N>=10
    y = np.column_stack([y0, y1, y2]).astype(np.float32)
    log_mask = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return X, y, log_mask


def test_preprocessamento_e_temperature_scaling_reduzem_logloss():
    X = np.array([[np.nan, 4.0], [np.nan, 4.0], [np.nan, 4.0]], dtype=np.float32)
    log_mask = np.array([1.0, 0.0], dtype=np.float32)
    med, mean, std = ajustar_preprocessamento(X, log_mask)
    # Coluna 0 toda NaN -> mediana 0, desvio 1 (proteção contra divisão por zero)
    assert med[0] == 0.0
    assert std[0] == 1.0 and std[1] == 1.0

    # Logits propositalmente superconfiantes (multiplicados por 4x) -> T ótimo > 1 reduz logloss
    rng = np.random.default_rng(11)
    z_verdadeiro = rng.normal(0.0, 1.2, size=800)
    p_verd = 1.0 / (1.0 + np.exp(-z_verdadeiro))
    y_bin = (rng.random(800) < p_verd).astype(np.float32)
    logits_extremos = (z_verdadeiro * 4.0).astype(np.float32)

    temp = ajustar_temperatura_logits(logits_extremos, y_bin)
    assert temp > 2.0

    def _logloss(z: np.ndarray) -> float:
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p)))

    assert _logloss(logits_extremos / temp) < _logloss(logits_extremos)


def test_treino_numpy_exportacao_onnx_opset17_tolerancia_nan_e_paridade(tmp_path: Path):
    X, y, log_mask = _gerar_dados_sinteticos_raios(n=240, n_feats=8)
    pesos = treinar_mlp_multihead_numpy(
        X[:180],
        y[:180],
        X[180:],
        y[180:],
        log_mask=log_mask,
        dim_oculta=16,
        epocas=6,
        tamanho_lote=64,
        taxa_aprendizado=0.01,
        semente=42,
    )

    assert pesos.temperaturas.shape == (3,)
    assert np.all(pesos.temperaturas > 0.0)

    # Exporta ONNX puro (sem PyTorch!) e valida inferência em mini-lotes com NaN
    arq_onnx = tmp_path / "mlp_raios_teste.onnx"
    exportar_mlp_raios_para_onnx(pesos, arq_onnx)
    assert arq_onnx.exists() and arq_onnx.stat().st_size > 1000

    _, probs_np = forward_mlp_numpy(X[180:], pesos)
    probs_onnx = inferir_mlp_raios_onnx(arq_onnx, X[180:], tamanho_lote=19)

    assert probs_onnx.shape == (60, 3)
    assert probs_onnx.dtype == np.float32
    assert np.all(np.isfinite(probs_onnx))
    assert float(probs_onnx.min()) >= 0.0 and float(probs_onnx.max()) <= 1.0
    erro_max = float(np.max(np.abs(probs_np - probs_onnx)))
    assert erro_max < 1e-4

    # Lote vazio retorna matriz vazia com formato (0, 3) sem falhar
    vazio = inferir_mlp_raios_onnx(arq_onnx, np.empty((0, 8), dtype=np.float32))
    assert vazio.shape == (0, 3)

    # Fail-Fast em entrada 1D inválida
    with pytest.raises(ValueError, match="2D"):
        inferir_mlp_raios_onnx(arq_onnx, np.zeros(8, dtype=np.float32))
