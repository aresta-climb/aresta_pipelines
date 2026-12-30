# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do núcleo compartilhado `MLP Multi-Head ONNX` (opset 17)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper

from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import (
    BlocoResidualPesos,
    ConstrutorGrafoOnnx,
    ajustar_fator_jensen,
    ajustar_preprocessamento,
    ajustar_temperatura_logits,
    auditar_artefato_onnx,
    calcular_ancora_dinamica_numpy,
    gerar_splits_espaco_temporais,
    inferir_sessao_onnx_cpu,
    layernorm_bwd,
    layernorm_fwd,
    preparar_entrada_isnan_numpy,
    sigmoid_segura,
    silu,
    silu_deriv,
    softplus_segura,
)


def test_preprocessamento_e_bloco_residual_onnx_tem_paridade_exata_com_numpy_sob_nan(tmp_path: Path):
    rng = np.random.default_rng(7)
    X_tr = rng.uniform(0.0, 10.0, size=(64, 4)).astype(np.float32)
    X_tr[:, 3] = np.nan  # coluna 100% NaN no treino exercita fallback 0.0 da mediana
    X_tr[:5, 0] = np.nan
    log_mask = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)

    med, media, desvio = ajustar_preprocessamento(X_tr, log_mask)
    assert med[3] == 0.0
    assert np.all(desvio >= 1e-5)

    w_in = rng.normal(0.0, 0.3, size=(8, 6)).astype(np.float32)
    b_in = np.zeros(6, dtype=np.float32)
    ln_g = np.ones(6, dtype=np.float32)
    ln_b = np.zeros(6, dtype=np.float32)
    bloco = BlocoResidualPesos(
        w1=rng.normal(0.0, 0.3, size=(6, 6)).astype(np.float32),
        b1=np.zeros(6, dtype=np.float32),
        ln1_g=np.ones(6, dtype=np.float32),
        ln1_b=np.zeros(6, dtype=np.float32),
        w2=rng.normal(0.0, 0.3, size=(6, 6)).astype(np.float32),
        b2=np.zeros(6, dtype=np.float32),
        ln2_g=np.ones(6, dtype=np.float32),
        ln2_b=np.zeros(6, dtype=np.float32),
    )

    construtor = ConstrutorGrafoOnnx()
    h_in, _ = construtor.adicionar_preprocessamento_isnan("features", med, media, desvio, log_mask)
    h0 = construtor.adicionar_silu(
        construtor.adicionar_linear_layernorm(h_in, w_in, b_in, ln_g, ln_b, "in"), "in"
    )
    h1 = construtor.adicionar_bloco_residual(h0, bloco, "b1")
    caminho = construtor.finalizar_e_salvar(
        "teste_residual",
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 4]),
        helper.make_tensor_value_info(h1, TensorProto.FLOAT, ["batch", 6]),
        tmp_path / "modelo_res.onnx",
    )

    X_va = np.array(
        [
            [2.0, -1.0, 5.0, np.nan],
            [np.nan, 3.0, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    h_np, _ = preparar_entrada_isnan_numpy(X_va, med, media, desvio, log_mask)
    z0, _, _ = layernorm_fwd(h_np @ w_in + b_in, ln_g, ln_b)
    a0 = silu(z0)
    u, _, _ = layernorm_fwd(a0 @ bloco.w1 + bloco.b1, bloco.ln1_g, bloco.ln1_b)
    v, _, _ = layernorm_fwd(silu(u) @ bloco.w2 + bloco.b2, bloco.ln2_g, bloco.ln2_b)
    ref = silu(a0 + v)

    audit = auditar_artefato_onnx(caminho, X_va, ref, tolerancia=1e-4)
    assert audit.contem_isnan is True
    assert audit.tamanho_bytes > 0
    assert audit.erro_max_paridade < 1e-4
    assert audit.total_nao_finitos == 0
    assert audit.latencia_ms_p50 >= 0.0

    # Inferência vazia preserva formato (0, 6) e entrada 1D lança ValueError
    vazio = inferir_sessao_onnx_cpu(caminho, np.empty((0, 4), dtype=np.float32))
    assert vazio.shape == (0, 6)
    with pytest.raises(ValueError, match="2D"):
        inferir_sessao_onnx_cpu(caminho, np.zeros(4, dtype=np.float32))


def test_ancora_dinamica_onnx_renormaliza_sobre_fontes_vivas_e_usa_fallback_em_100pct_nan(tmp_path: Path):
    indices = (0, 1, 2)
    logits = np.array([1.0, 0.0, -0.5], dtype=np.float32)

    for aplicar_log1p, nome in ((False, "linear"), (True, "log")):
        c = ConstrutorGrafoOnnx()
        anc, n_vivos = c.adicionar_ancora_dinamica(
            "features",
            indices,
            logits,
            fallback_escalar=2.5,
            aplicar_log1p=aplicar_log1p,
            prefixo=f"anc_{nome}",
        )
        out = f"out_{nome}"
        c.nos.append(helper.make_node("Concat", [anc, n_vivos], [out], axis=1))
        caminho = c.finalizar_e_salvar(
            f"teste_anc_{nome}",
            helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 4]),
            helper.make_tensor_value_info(out, TensorProto.FLOAT, ["batch", 2]),
            tmp_path / f"anc_{nome}.onnx",
        )

        X = np.array(
            [
                [10.0, 20.0, 30.0, 99.0],
                [np.nan, 20.0, 30.0, 99.0],  # queda do primeiro modelo
                [np.nan, np.nan, np.nan, 99.0],  # queda de 100% dos modelos -> fallback
            ],
            dtype=np.float32,
        )
        anc_ref, nv_ref = calcular_ancora_dinamica_numpy(
            X, indices, logits, fallback_escalar=2.5, aplicar_log1p=aplicar_log1p
        )
        ref = np.column_stack([anc_ref, nv_ref])

        audit = auditar_artefato_onnx(caminho, X, ref, tolerancia=1e-4)
        assert audit.erro_max_paridade < 1e-4
        assert np.isclose(anc_ref[2], 2.5, atol=1e-5)
        assert nv_ref.tolist() == [3.0, 2.0, 0.0]


def test_auditor_rejeita_grafo_sem_isnan_e_violacao_de_tolerancia(tmp_path: Path):
    c = ConstrutorGrafoOnnx()
    c_um = c.adicionar_constante("um", np.array([1.0], dtype=np.float32))
    c.nos.append(helper.make_node("Add", ["features", c_um], ["saida"]))
    caminho_sem_isnan = c.finalizar_e_salvar(
        "sem_isnan",
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 2]),
        helper.make_tensor_value_info("saida", TensorProto.FLOAT, ["batch", 2]),
        tmp_path / "sem_isnan.onnx",
    )
    X = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="IsNaN"):
        auditar_artefato_onnx(caminho_sem_isnan, X, X + 1.0)

    # Grafo com IsNaN mas saída divergente e saída com NaN
    c2 = ConstrutorGrafoOnnx()
    c2.nos.append(helper.make_node("IsNaN", ["features"], ["m"]))
    c2.nos.append(helper.make_node("Cast", ["m"], ["mf"], to=TensorProto.FLOAT))
    c2.nos.append(helper.make_node("Add", ["features", "mf"], ["saida"]))
    caminho_com = c2.finalizar_e_salvar(
        "com_isnan",
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 2]),
        helper.make_tensor_value_info("saida", TensorProto.FLOAT, ["batch", 2]),
        tmp_path / "com_isnan.onnx",
    )
    with pytest.raises(ValueError, match="Paridade"):
        auditar_artefato_onnx(caminho_com, X, X + 5.0, tolerancia=1e-4)
    X_nan = np.array([[np.nan, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="não finitos"):
        auditar_artefato_onnx(caminho_com, X_nan, np.zeros((1, 2), dtype=np.float32))


def test_calibracao_temperatura_jensen_derivadas_e_splits_espaco_temporais_com_embargo():
    # Derivadas numéricas de SiLU, LayerNorm e Softplus
    z = np.array([[-2.0, 0.5, 3.0], [1.0, -0.3, 2.0]], dtype=np.float32)
    eps = 1e-3
    num_silu = (silu(z + eps) - silu(z - eps)) / (2 * eps)
    assert np.allclose(silu_deriv(z), num_silu, atol=2e-3)
    assert np.all(softplus_segura(np.array([-50.0, 0.0, 50.0], dtype=np.float32)) >= 0.0)
    assert np.all((sigmoid_segura(z) > 0.0) & (sigmoid_segura(z) < 1.0))

    g = np.array([1.2, 0.8, 1.0], dtype=np.float32)
    b = np.array([0.1, -0.1, 0.0], dtype=np.float32)
    _, xh, inv = layernorm_fwd(z, g, b)
    dz, dg, db = layernorm_bwd(np.ones_like(z), xh, inv, g)
    assert dz.shape == z.shape and dg.shape == g.shape and db.shape == b.shape

    # Temperature Scaling reduz log-loss em logits superconfiantes
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, size=400).astype(np.float64)
    logits = np.where(y > 0.5, 4.0, -4.0) + rng.normal(0.0, 3.5, size=400)
    temp = ajustar_temperatura_logits(logits, y)
    assert temp > 1.2

    # Fator Jensen corrige subestimação e lida com soma bruta zero
    assert np.isclose(ajustar_fator_jensen(np.array([1.0, 3.0]), np.array([2.0, 6.0])), 2.0)
    assert ajustar_fator_jensen(np.array([0.0, 0.0]), np.array([0.0, 0.0])) == 1.0

    # Validação cruzada 5-Fold Espaço-Temporal estrita com embargo ±2 dias
    inicio = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    lats, lons, ts_list = [], [], []
    for bloco in range(10):
        for dia in range(30):
            lats.append(-20.0 - bloco * 0.7)
            lons.append(-44.0 - (bloco % 3) * 0.7)
            ts_list.append(inicio + timedelta(days=dia))
    lats_a = np.asarray(lats, dtype=np.float64)
    lons_a = np.asarray(lons, dtype=np.float64)
    ts_s = np.array([t.timestamp() for t in ts_list], dtype=np.float64)

    splits = gerar_splits_espaco_temporais(lats_a, lons_a, ts_s, n_folds=5, embargo_dias=2)
    assert len(splits) == 5
    blocos_esp = np.floor(lats_a / 0.5).astype(np.int64) * 100_000 + np.floor(lons_a / 0.5).astype(np.int64)
    embargo_s = 2 * 86_400.0
    for m_tr, m_va in splits:
        assert m_va.sum() > 0 and m_tr.sum() > 0
        assert not np.any(m_tr & m_va)
        assert set(blocos_esp[m_tr]).isdisjoint(set(blocos_esp[m_va]))
        t_min, t_max = ts_s[m_va].min(), ts_s[m_va].max()
        assert not np.any((ts_s[m_tr] >= t_min - embargo_s) & (ts_s[m_tr] <= t_max + embargo_s))
