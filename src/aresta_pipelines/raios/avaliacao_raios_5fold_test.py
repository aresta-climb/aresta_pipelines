# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD, zero mocks) de validação espacial 5-Fold e exportação de raios."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aresta_pipelines.raios.avaliacao_raios_5fold import (
    atribuir_folds_espaciais,
    calcular_metricas_probabilisticas,
    exportar_pacote_modelo_raios_v1,
    resumir_faixas_ux_observadas,
)
from aresta_pipelines.raios.modelo_mlp_onnx import treinar_mlp_multihead_numpy


def test_folds_espaciais_metricas_probabilisticas_e_resumo_ux():
    lats = np.array([-20.2, -20.1, -22.7, -22.6, -15.0, -10.0, -25.0, -30.0, -5.0, -12.0])
    lons = np.array([-44.2, -44.1, -43.2, -43.1, -47.0, -40.0, -49.0, -51.0, -60.0, -41.0])
    folds = atribuir_folds_espaciais(lats, lons, n_folds=5)
    assert folds.shape == (10,)
    # Pontos no mesmo bloco 0,5° recebem o mesmo fold (zero vazamento espacial)
    assert folds[0] == folds[1]
    assert folds[2] == folds[3]
    assert len(set(folds.tolist())) == 5

    # Métricas probabilísticas sobre probabilidades bem separadas
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int8)
    p = np.array([0.05, 0.08, 0.20, 0.30, 0.10, 0.60, 0.80, 0.90, 0.75, 0.50], dtype=np.float32)
    m = calcular_metricas_probabilisticas(y, p)
    assert m["auc_roc"] == 1.0
    assert m["bss"] > 0.5
    assert m["csi_otimo"] == 1.0
    assert 0.0 <= m["ece"] < 0.25

    # Caso degenerado (classe única) retorna NaN sem quebrar
    m_deg = calcular_metricas_probabilisticas(np.zeros(4, dtype=np.int8), np.full(4, 0.1, dtype=np.float32))
    assert np.isnan(m_deg["auc_roc"])

    # Resumo por faixas UX (<15%, 15-40%, 40-70%, >=70%)
    y15 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0], dtype=np.int8)
    y10 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)
    faixas = resumir_faixas_ux_observadas(p, y, y15, y10)
    assert [f["nivel"] for f in faixas] == ["baixo", "atencao", "alto", "muito_alto"]
    assert faixas[0]["taxa_real_25km"] == 0.0
    assert faixas[3]["taxa_real_25km"] == 1.0
    assert faixas[3]["taxa_real_15km"] == 1.0


def test_exportar_pacote_modelo_raios_v1_gera_onnx_manifesto_e_ficha_tecnica(tmp_path: Path):
    rng = np.random.default_rng(19)
    X = rng.normal(0.0, 1.0, size=(80, 4)).astype(np.float32)
    y = (X[:, :3] > 0.0).astype(np.float32)
    log_mask = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    pesos = treinar_mlp_multihead_numpy(X[:60], y[:60], X[60:], y[60:], log_mask, dim_oculta=8, epocas=4)

    ficha_src = tmp_path / "ficha_origem.md"
    ficha_src.write_text("# Ficha Teste\n", encoding="utf-8")
    dir_out = tmp_path / "previsao_raios_v1"

    manifesto = exportar_pacote_modelo_raios_v1(
        pesos=pesos,
        nomes_features=("f0", "f1", "f2", "f3"),
        X_auditoria=X[60:],
        metricas_5fold={"auc_d0": 0.92},
        dir_saida=dir_out,
        caminho_ficha_origem=ficha_src,
    )

    assert (dir_out / "mlp_raios_multihead_7d_v1.onnx").exists()
    assert (dir_out / "manifesto.json").exists()
    assert (dir_out / "metricas_5fold.json").exists()
    assert (dir_out / "FICHA_TECNICA.md").read_text(encoding="utf-8") == "# Ficha Teste\n"
    assert manifesto["erro_max_paridade_onnx"] < 1e-4
    assert len(str(manifesto["sha256_onnx"])) == 64

    lido = json.loads((dir_out / "manifesto.json").read_text(encoding="utf-8"))
    assert lido["n_features"] == 4

    with pytest.raises(ValueError, match="features"):
        exportar_pacote_modelo_raios_v1(
            pesos=pesos,
            nomes_features=("apenas_uma",),
            X_auditoria=X[60:],
            metricas_5fold={},
            dir_saida=tmp_path / "invalido",
        )
