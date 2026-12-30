# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD, zero mocks) de avaliação e empacotamento de raios v2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aresta_pipelines.raios.avaliacao_raios_5fold import (
    atribuir_folds_espaciais,
    auditar_violacoes_inclusao_raios,
    calcular_metricas_probabilisticas,
    exportar_pacote_modelo_raios_v2,
    resumir_faixas_ux_observadas,
)
from aresta_pipelines.raios.features_raios_7d import COLUNAS_FEATURES_RAIOS_7D_V2
from aresta_pipelines.raios.modelo_mlp_onnx import treinar_mlp_raios_v2_numpy


def test_folds_metricas_ux_e_auditoria_violacoes_inclusao():
    lats = np.array([-20.2, -20.1, -22.7, -22.6, -15.0, -10.0, -25.0, -30.0, -5.0, -12.0])
    lons = np.array([-44.2, -44.1, -43.2, -43.1, -47.0, -40.0, -49.0, -51.0, -60.0, -41.0])
    folds = atribuir_folds_espaciais(lats, lons, n_folds=5)
    assert folds[0] == folds[1] and folds[2] == folds[3] and len(set(folds.tolist())) == 5

    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int8)
    p = np.array([0.05, 0.08, 0.20, 0.30, 0.10, 0.60, 0.80, 0.90, 0.75, 0.50], dtype=np.float32)
    m = calcular_metricas_probabilisticas(y, p)
    assert m["auc_roc"] == 1.0 and m["bss"] > 0.5 and m["csi_otimo"] == 1.0

    m_deg = calcular_metricas_probabilisticas(np.zeros(4, dtype=np.int8), np.full(4, 0.1, dtype=np.float32))
    assert np.isnan(m_deg["auc_roc"])

    y15 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0], dtype=np.int8)
    y10 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)
    faixas = resumir_faixas_ux_observadas(p, y, y15, y10)
    assert [f["nivel"] for f in faixas] == ["baixo", "atencao", "alto", "muito_alto"]
    assert faixas[0]["taxa_real_25km"] == 0.0 and faixas[3]["taxa_real_15km"] == 1.0

    # Auditoria de violações físicas de inclusão: p15 <= p25 e p10 <= p25
    probs_ok = np.array([[0.8, 0.5, 0.6], [0.2, 0.1, 0.05]], dtype=np.float32)
    assert auditar_violacoes_inclusao_raios(probs_ok)["total_violacoes"] == 0
    probs_ruim = np.array([[0.4, 0.55, 0.45]], dtype=np.float32)
    res_v = auditar_violacoes_inclusao_raios(probs_ruim)
    assert res_v["p15_maior_p25"] == 1 and res_v["p10_maior_p25"] == 1 and res_v["total_violacoes"] == 1


def test_exportar_pacote_modelo_raios_v2_gera_onnx_manifesto_e_fichas(tmp_path: Path):
    rng = np.random.default_rng(19)
    X = rng.normal(0.0, 1.0, size=(80, 96)).astype(np.float32)
    y = (X[:, :3] > 0.0).astype(np.float32)
    pesos = treinar_mlp_raios_v2_numpy(X[:60], y[:60], X[60:], y[60:], dim_oculta=12, epocas=3)

    ficha_src = tmp_path / "ficha_origem.md"
    ficha_src.write_text("# Ficha Raios v2\n", encoding="utf-8")
    dir_out = tmp_path / "previsao_raios_v2"

    manifesto = exportar_pacote_modelo_raios_v2(
        pesos=pesos,
        nomes_features=COLUNAS_FEATURES_RAIOS_7D_V2,
        X_auditoria=X[60:],
        metricas_5fold={"auc_d0": 0.9056},
        dir_saida=dir_out,
        caminho_ficha_origem=ficha_src,
    )

    assert (dir_out / "mlp_raios_multihead_7d_v2.onnx").exists()
    assert (dir_out / "manifesto.json").exists()
    assert (dir_out / "metricas_5fold.json").exists()
    assert (dir_out / "FICHA_TECNICA.md").read_text(encoding="utf-8") == "# Ficha Raios v2\n"
    assert (dir_out / "arquitetura_mlp_multihead_onnx.md").exists()
    assert manifesto["erro_max_paridade_onnx"] < 1e-4
    assert manifesto["violacoes_fisicas_auditoria"] == 0
    assert len(str(manifesto["sha256_onnx"])) == 64

    lido = json.loads((dir_out / "manifesto.json").read_text(encoding="utf-8"))
    assert lido["n_features"] == 96

    with pytest.raises(ValueError, match="features"):
        exportar_pacote_modelo_raios_v2(
            pesos=pesos,
            nomes_features=("apenas_uma",),
            X_auditoria=X[60:],
            metricas_5fold={},
            dir_saida=tmp_path / "invalido",
        )
