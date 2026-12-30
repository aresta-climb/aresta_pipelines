# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Consenso Unificado de Chuva 7d v1 (`6 h` e `24 h BRT` — `MLP Wide & Deep Residual ONNX`).

Funde os `12` pilares meteorológicos canônicos em um único artefato ONNX por escala (`opset 17`,
`ir_version = 9`, zero `PyTorch` e zero `XGBoost` em produção):
- `6 h BRT`: `features [batch, 107]` → `previsoes_4cabecas [batch, 4]`;
- `24 h BRT`: `features [batch, 86]` → `previsoes_4cabecas [batch, 4]`;
- Embute no grafo ONNX máscara `IsNaN`, âncora dinâmica de precipitação (`log1p`) ponderada por
  precisão sobre modelos vivos, ramo linear *Wide* + bloco residual *Deep*, *Temperature Scaling*
  e fator de Jensen condicionais a `IsNaN(wn3_imerg)` e monotonicidade estrutural
  (`chuva_mm >= 0`, `0 <= p10 <= p2 <= p02 <= 1`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from onnx import TensorProto, helper

from aresta_pipelines.consenso.pilares_canonicos import (
    COLUNAS_CHUVA_6H_107,
    COLUNAS_CHUVA_24H_86,
    IDX_COLUNAS_CHUVA_POR_PILAR,
    SINAIS_PRECIPITACAO_13,
    extrair_matriz_features_por_contrato,
    mascara_log1p_chuva,
)
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import (
    BlocoResidualPesos,
    ConstrutorGrafoOnnx,
    ajustar_fator_jensen,
    ajustar_preprocessamento,
    ajustar_temperatura_logits,
    calcular_ancora_dinamica_numpy,
    inferir_sessao_onnx_cpu,
    layernorm_bwd,
    layernorm_fwd,
    preparar_entrada_isnan_numpy,
    sigmoid_segura,
    silu,
    silu_deriv,
    softplus_segura,
)
from aresta_pipelines.producao.r2_sigv4 import relatar_erro_sentry

MAX_LOG_INT_CHUVA = np.float32(6.2)
LIMIARES_CHUVA_MM: tuple[float, float, float] = (0.2, 2.0, 10.0)


@dataclass(frozen=True)
class PesosMlpChuvaWideDeep:
    """Pesos independentes de framework do Consenso de Chuva 7d (`6 h` ou `24 h BRT`)."""

    escala: str  # "6h" ou "24h"
    mediana: np.ndarray
    media: np.ndarray
    desvio: np.ndarray
    logits_anc_prec: np.ndarray  # (13,)
    w_wide: np.ndarray  # (2*D + 2, 4)
    b_wide: np.ndarray  # (4,)
    w_in: np.ndarray  # (2*D + 2, H)
    b_in: np.ndarray  # (H,)
    ln_in_g: np.ndarray  # (H,)
    ln_in_b: np.ndarray  # (H,)
    bloco1: BlocoResidualPesos
    w_deep: np.ndarray  # (H, 4)
    b_deep: np.ndarray  # (4,)
    temp_com_wn3: np.ndarray  # (3,)
    temp_sem_wn3: np.ndarray  # (3,)
    fj_com_wn3: float
    fj_sem_wn3: float


def _colunas_e_indices_prec(escala: str) -> tuple[tuple[str, ...], tuple[int, ...], np.ndarray]:
    if escala == "6h":
        cols = COLUNAS_CHUVA_6H_107
    elif escala == "24h":
        cols = COLUNAS_CHUVA_24H_86
    else:
        raise ValueError(f"Escala inválida para consenso de chuva: {escala!r}. Use '6h' ou '24h'.")
    idx_map = {c: i for i, c in enumerate(cols)}
    idx_prec = tuple(idx_map[c] for c in SINAIS_PRECIPITACAO_13)
    return cols, idx_prec, mascara_log1p_chuva(escala)


def _forward_bruto_chuva_numpy(X: np.ndarray, pesos: PesosMlpChuvaWideDeep) -> tuple[np.ndarray, np.ndarray]:
    _, idx_prec, log_mask = _colunas_e_indices_prec(pesos.escala)
    X_f = np.asarray(X, dtype=np.float32)
    h_prep, is_nan = preparar_entrada_isnan_numpy(X_f, pesos.mediana, pesos.media, pesos.desvio, log_mask)
    anc, nv = calcular_ancora_dinamica_numpy(
        X_f, idx_prec, pesos.logits_anc_prec, fallback_escalar=0.0, aplicar_log1p=True
    )
    h_all = np.concatenate([h_prep, anc[:, None], nv[:, None]], axis=1)

    wide = h_all @ pesos.w_wide + pesos.b_wide
    h0, _, _ = layernorm_fwd(h_all @ pesos.w_in + pesos.b_in, pesos.ln_in_g, pesos.ln_in_b)
    h0 = silu(h0)
    u, _, _ = layernorm_fwd(h0 @ pesos.bloco1.w1 + pesos.bloco1.b1, pesos.bloco1.ln1_g, pesos.bloco1.ln1_b)
    v, _, _ = layernorm_fwd(silu(u) @ pesos.bloco1.w2 + pesos.bloco1.b2, pesos.bloco1.ln2_g, pesos.bloco1.ln2_b)
    h1 = silu(h0 + v)
    deep = h1 @ pesos.w_deep + pesos.b_deep
    return (wide + deep).astype(np.float32), is_nan[:, 0:1]


def forward_consenso_chuva_numpy(X: np.ndarray, pesos: PesosMlpChuvaWideDeep) -> np.ndarray:
    """Executa o forward calibrado em NumPy retornando `[chuva_mm, p02, p2, p10]`."""
    head, wn3_nan = _forward_bruto_chuva_numpy(X, pesos)
    z_int = head[:, 0:1]
    logits_3 = head[:, 1:4]

    temps = np.where(wn3_nan, pesos.temp_sem_wn3[None, :], pesos.temp_com_wn3[None, :]).astype(np.float32)
    probs = sigmoid_segura(logits_3 / temps)
    p02 = np.clip(probs[:, 0:1], 0.0, 1.0)
    p2 = np.minimum(np.clip(probs[:, 1:2], 0.0, 1.0), p02)
    p10 = np.minimum(np.clip(probs[:, 2:3], 0.0, 1.0), p2)

    log_int = np.clip(softplus_segura(z_int), 0.0, MAX_LOG_INT_CHUVA)
    fj = np.where(wn3_nan, np.float32(pesos.fj_sem_wn3), np.float32(pesos.fj_com_wn3))
    chuva = np.clip(p02 * np.expm1(log_int) * fj, 0.0, None).astype(np.float32)
    return np.concatenate([chuva, p02, p2, p10], axis=1).astype(np.float32)


def _aplicar_model_dropout_chuva(X_lote: np.ndarray, escala: str, rng: np.random.Generator) -> np.ndarray:
    x_d = X_lote.copy()
    idx_p = IDX_COLUNAS_CHUVA_POR_PILAR[escala]
    u = rng.random(len(x_d))
    x_d[np.ix_(u < 0.22, idx_p["wn3"])] = np.nan
    m_aifs = (u >= 0.22) & (u < 0.30)
    x_d[np.ix_(m_aifs, idx_p["aifs_single"] + idx_p["aifs_ens"])] = np.nan
    m_nwp = (u >= 0.30) & (u < 0.40)
    x_d[np.ix_(m_nwp, idx_p["ifs"] + idx_p["icon"] + idx_p["gfs"])] = np.nan
    return x_d


def treinar_consenso_chuva_numpy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    escala: str,
    dim_oculta: int = 64,
    epocas: int = 16,
    tamanho_lote: int = 128,
    taxa_aprendizado: float = 3e-3,
    weight_decay: float = 3e-4,
    semente: int = 42,
) -> PesosMlpChuvaWideDeep:
    """Treina o Consenso de Chuva 7d (`6 h` ou `24 h`) em NumPy puro com *Structured Dropout*."""
    cols, idx_prec, log_mask = _colunas_e_indices_prec(escala)
    rng = np.random.default_rng(semente)
    X_f = np.asarray(X_tr, dtype=np.float32)
    y_f = np.asarray(y_tr, dtype=np.float32)
    med, media, desvio = ajustar_preprocessamento(X_f, log_mask)
    y_bins_tr = np.column_stack([(y_f >= lim).astype(np.float32) for lim in LIMIARES_CHUVA_MM])
    y_log_tr = np.log1p(np.clip(y_f, 0.0, None)).astype(np.float32)

    logits_anc = np.zeros(len(idx_prec), dtype=np.float32)
    d_all = 2 * len(cols) + 2
    h_dim = dim_oculta

    def _init_w(m: int, n: int) -> np.ndarray:
        return rng.normal(0.0, math.sqrt(2.0 / m), size=(m, n)).astype(np.float32)

    params: dict[str, np.ndarray] = {
        "w_wide": np.zeros((d_all, 4), dtype=np.float32),
        "b_wide": np.zeros(4, dtype=np.float32),
        "w_in": _init_w(d_all, h_dim),
        "b_in": np.zeros(h_dim, dtype=np.float32),
        "ln_in_g": np.ones(h_dim, dtype=np.float32),
        "ln_in_b": np.zeros(h_dim, dtype=np.float32),
        "b1_w1": _init_w(h_dim, h_dim),
        "b1_b1": np.zeros(h_dim, dtype=np.float32),
        "b1_ln1_g": np.ones(h_dim, dtype=np.float32),
        "b1_ln1_b": np.zeros(h_dim, dtype=np.float32),
        "b1_w2": _init_w(h_dim, h_dim),
        "b1_b2": np.zeros(h_dim, dtype=np.float32),
        "b1_ln2_g": np.ones(h_dim, dtype=np.float32),
        "b1_ln2_b": np.zeros(h_dim, dtype=np.float32),
        "w_deep": np.zeros((h_dim, 4), dtype=np.float32),
        "b_deep": np.zeros(4, dtype=np.float32),
    }
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    passo = 0

    for _ in range(epocas):
        perm = rng.permutation(len(X_f))
        for ini in range(0, len(X_f), tamanho_lote):
            sl = perm[ini : ini + tamanho_lote]
            xb_raw = _aplicar_model_dropout_chuva(X_f[sl], escala, rng)
            h_prep, _ = preparar_entrada_isnan_numpy(xb_raw, med, media, desvio, log_mask)
            anc, nv = calcular_ancora_dinamica_numpy(
                xb_raw, idx_prec, logits_anc, fallback_escalar=0.0, aplicar_log1p=True
            )
            h_all = np.concatenate([h_prep, anc[:, None], nv[:, None]], axis=1)
            yb_bins = y_bins_tr[sl]
            yb_log = y_log_tr[sl]
            nb = float(len(sl))

            z0 = h_all @ params["w_in"] + params["b_in"]
            ln0, xh0, inv0 = layernorm_fwd(z0, params["ln_in_g"], params["ln_in_b"])
            h0 = silu(ln0)
            z1 = h0 @ params["b1_w1"] + params["b1_b1"]
            ln1, xh1, inv1 = layernorm_fwd(z1, params["b1_ln1_g"], params["b1_ln1_b"])
            u1 = silu(ln1)
            z2 = u1 @ params["b1_w2"] + params["b1_b2"]
            ln2, xh2, inv2 = layernorm_fwd(z2, params["b1_ln2_g"], params["b1_ln2_b"])
            soma = h0 + ln2
            h1 = silu(soma)

            head = (h_all @ params["w_wide"] + params["b_wide"]) + (h1 @ params["w_deep"] + params["b_deep"])
            z_int = head[:, 0]
            probs = sigmoid_segura(head[:, 1:4])

            d_head = np.zeros_like(head, dtype=np.float32)
            pos = yb_bins[:, 0] > 0.5
            n_pos = max(float(pos.sum()), 1.0)
            d_head[:, 0] = np.where(pos, (softplus_segura(z_int) - yb_log) * sigmoid_segura(z_int) / n_pos, 0.0)
            d_head[:, 1:4] = (1.5 * (probs - yb_bins) / (nb * 3.0)).astype(np.float32)

            grads: dict[str, np.ndarray] = {
                "w_wide": (h_all.T @ d_head).astype(np.float32),
                "b_wide": d_head.sum(axis=0).astype(np.float32),
                "w_deep": (h1.T @ d_head).astype(np.float32),
                "b_deep": d_head.sum(axis=0).astype(np.float32),
            }
            dh1 = (d_head @ params["w_deep"].T).astype(np.float32)
            dsoma = dh1 * silu_deriv(soma)
            dz2, dg2, db2 = layernorm_bwd(dsoma, xh2, inv2, params["b1_ln2_g"])
            grads["b1_ln2_g"] = dg2
            grads["b1_ln2_b"] = db2
            grads["b1_w2"] = (u1.T @ dz2).astype(np.float32)
            grads["b1_b2"] = dz2.sum(axis=0).astype(np.float32)
            dln1 = (dz2 @ params["b1_w2"].T) * silu_deriv(ln1)
            dz1, dg1, db1 = layernorm_bwd(dln1, xh1, inv1, params["b1_ln1_g"])
            grads["b1_ln1_g"] = dg1
            grads["b1_ln1_b"] = db1
            grads["b1_w1"] = (h0.T @ dz1).astype(np.float32)
            grads["b1_b1"] = dz1.sum(axis=0).astype(np.float32)
            dh0 = (dsoma + dz1 @ params["b1_w1"].T).astype(np.float32)
            dz0, dg0, db0 = layernorm_bwd(dh0 * silu_deriv(ln0), xh0, inv0, params["ln_in_g"])
            grads["ln_in_g"] = dg0
            grads["ln_in_b"] = db0
            grads["w_in"] = (h_all.T @ dz0).astype(np.float32)
            grads["b_in"] = dz0.sum(axis=0).astype(np.float32)

            passo += 1
            b1_c = 1.0 - 0.9**passo
            b2_c = 1.0 - 0.999**passo
            for k, g_arr in grads.items():
                m_adam[k] = 0.9 * m_adam[k] + 0.1 * g_arr
                v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g_arr * g_arr)
                m_hat = m_adam[k] / b1_c
                v_hat = v_adam[k] / b2_c
                if k.startswith("w_") or k.endswith(("w1", "w2")):
                    params[k] *= np.float32(1.0 - taxa_aprendizado * weight_decay)
                params[k] -= np.float32(taxa_aprendizado) * (m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

    bruto = PesosMlpChuvaWideDeep(
        escala=escala,
        mediana=med,
        media=media,
        desvio=desvio,
        logits_anc_prec=logits_anc,
        w_wide=params["w_wide"],
        b_wide=params["b_wide"],
        w_in=params["w_in"],
        b_in=params["b_in"],
        ln_in_g=params["ln_in_g"],
        ln_in_b=params["ln_in_b"],
        bloco1=BlocoResidualPesos(
            params["b1_w1"],
            params["b1_b1"],
            params["b1_ln1_g"],
            params["b1_ln1_b"],
            params["b1_w2"],
            params["b1_b2"],
            params["b1_ln2_g"],
            params["b1_ln2_b"],
        ),
        w_deep=params["w_deep"],
        b_deep=params["b_deep"],
        temp_com_wn3=np.ones(3, dtype=np.float32),
        temp_sem_wn3=np.ones(3, dtype=np.float32),
        fj_com_wn3=1.0,
        fj_sem_wn3=1.0,
    )

    y_v = np.asarray(y_val, dtype=np.float64)
    y_v_bins = np.column_stack([(y_v >= lim).astype(np.float64) for lim in LIMIARES_CHUVA_MM])
    X_val_sem = np.asarray(X_val, dtype=np.float32).copy()
    X_val_sem[:, IDX_COLUNAS_CHUVA_POR_PILAR[escala]["wn3"]] = np.nan

    head_com, _ = _forward_bruto_chuva_numpy(X_val, bruto)
    head_sem, _ = _forward_bruto_chuva_numpy(X_val_sem, bruto)
    t_com = np.array([ajustar_temperatura_logits(head_com[:, 1 + j], y_v_bins[:, j]) for j in range(3)], dtype=np.float32)
    t_sem = np.array([ajustar_temperatura_logits(head_sem[:, 1 + j], y_v_bins[:, j]) for j in range(3)], dtype=np.float32)

    p02_com = sigmoid_segura(head_com[:, 1] / t_com[0])
    p02_sem = sigmoid_segura(head_sem[:, 1] / t_sem[0])
    int_com = np.expm1(np.clip(softplus_segura(head_com[:, 0]), 0.0, MAX_LOG_INT_CHUVA))
    int_sem = np.expm1(np.clip(softplus_segura(head_sem[:, 0]), 0.0, MAX_LOG_INT_CHUVA))

    return PesosMlpChuvaWideDeep(
        escala=escala,
        mediana=bruto.mediana,
        media=bruto.media,
        desvio=bruto.desvio,
        logits_anc_prec=bruto.logits_anc_prec,
        w_wide=bruto.w_wide,
        b_wide=bruto.b_wide,
        w_in=bruto.w_in,
        b_in=bruto.b_in,
        ln_in_g=bruto.ln_in_g,
        ln_in_b=bruto.ln_in_b,
        bloco1=bruto.bloco1,
        w_deep=bruto.w_deep,
        b_deep=bruto.b_deep,
        temp_com_wn3=t_com,
        temp_sem_wn3=t_sem,
        fj_com_wn3=ajustar_fator_jensen(p02_com * int_com, y_v),
        fj_sem_wn3=ajustar_fator_jensen(p02_sem * int_sem, y_v),
    )


def exportar_consenso_chuva_para_onnx(pesos: PesosMlpChuvaWideDeep, destino_onnx: Path) -> Path:
    """Exporta `consenso_chuva_{6h|24h}_v1_mlp_onnx.onnx` (`opset 17`, `ir_version = 9`) sem `PyTorch`."""
    cols, idx_prec, log_mask = _colunas_e_indices_prec(pesos.escala)
    c = ConstrutorGrafoOnnx()
    h_prep, is_nan = c.adicionar_preprocessamento_isnan(
        "features", pesos.mediana, pesos.media, pesos.desvio, log_mask
    )
    anc, nv = c.adicionar_ancora_dinamica(
        "features",
        idx_prec,
        pesos.logits_anc_prec,
        fallback_escalar=0.0,
        aplicar_log1p=True,
        prefixo="anc_prec",
    )
    c.nos.append(helper.make_node("Concat", [h_prep, anc, nv], ["h_all"], axis=1))

    ww = c.adicionar_constante("wide_w", np.asarray(pesos.w_wide, dtype=np.float32))
    bw = c.adicionar_constante("wide_b", np.asarray(pesos.b_wide, dtype=np.float32))
    c.nos.append(helper.make_node("MatMul", ["h_all", ww], ["wide_mm"]))
    c.nos.append(helper.make_node("Add", ["wide_mm", bw], ["wide_out"]))

    h0 = c.adicionar_silu(
        c.adicionar_linear_layernorm("h_all", pesos.w_in, pesos.b_in, pesos.ln_in_g, pesos.ln_in_b, "in"), "in"
    )
    h1 = c.adicionar_bloco_residual(h0, pesos.bloco1, "b1")
    wd = c.adicionar_constante("deep_w", np.asarray(pesos.w_deep, dtype=np.float32))
    bd = c.adicionar_constante("deep_b", np.asarray(pesos.b_deep, dtype=np.float32))
    c.nos.append(helper.make_node("MatMul", [h1, wd], ["deep_mm"]))
    c.nos.append(helper.make_node("Add", ["deep_mm", bd], ["deep_out"]))
    c.nos.append(helper.make_node("Add", ["wide_out", "deep_out"], ["head_bruto"]))

    c_ax1 = c.adicionar_constante("ax1", np.array([1], dtype=np.int64))
    c_s0 = c.adicionar_constante("s0", np.array([0], dtype=np.int64))
    c_s1 = c.adicionar_constante("s1", np.array([1], dtype=np.int64))
    c_s2 = c.adicionar_constante("s2", np.array([2], dtype=np.int64))
    c_s3 = c.adicionar_constante("s3", np.array([3], dtype=np.int64))
    c_s4 = c.adicionar_constante("s4", np.array([4], dtype=np.int64))

    c.nos.append(helper.make_node("Slice", [is_nan, c_s0, c_s1, c_ax1], ["wn3_is_nan"]))
    c.nos.append(helper.make_node("Slice", ["head_bruto", c_s0, c_s1, c_ax1], ["z_int"]))
    c.nos.append(helper.make_node("Slice", ["head_bruto", c_s1, c_s4, c_ax1], ["logits_3"]))

    ct_com = c.adicionar_constante("temp_com_wn3", np.asarray(pesos.temp_com_wn3, dtype=np.float32))
    ct_sem = c.adicionar_constante("temp_sem_wn3", np.asarray(pesos.temp_sem_wn3, dtype=np.float32))
    c.nos.append(helper.make_node("Where", ["wn3_is_nan", ct_sem, ct_com], ["temp_eff"]))
    c.nos.append(helper.make_node("Div", ["logits_3", "temp_eff"], ["logits_cal"]))
    c.nos.append(helper.make_node("Sigmoid", ["logits_cal"], ["probs_raw"]))

    c_zero = c.adicionar_constante("c_zero", np.array(0.0, dtype=np.float32))
    c_um = c.adicionar_constante("c_um", np.array(1.0, dtype=np.float32))
    c_max_log = c.adicionar_constante("c_max_log", np.array(float(MAX_LOG_INT_CHUVA), dtype=np.float32))

    c.nos.append(helper.make_node("Clip", ["probs_raw", c_zero, c_um], ["probs_clip"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s0, c_s1, c_ax1], ["p02"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s1, c_s2, c_ax1], ["p2_raw"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s2, c_s3, c_ax1], ["p10_raw"]))
    c.nos.append(helper.make_node("Min", ["p2_raw", "p02"], ["p2"]))
    c.nos.append(helper.make_node("Min", ["p10_raw", "p2"], ["p10"]))

    cfj_com = c.adicionar_constante("fj_com_wn3", np.array(pesos.fj_com_wn3, dtype=np.float32))
    cfj_sem = c.adicionar_constante("fj_sem_wn3", np.array(pesos.fj_sem_wn3, dtype=np.float32))
    c.nos.append(helper.make_node("Where", ["wn3_is_nan", cfj_sem, cfj_com], ["fj_eff"]))
    c.nos.append(helper.make_node("Softplus", ["z_int"], ["z_int_sp"]))
    c.nos.append(helper.make_node("Clip", ["z_int_sp", c_zero, c_max_log], ["log_int"]))
    c.nos.append(helper.make_node("Exp", ["log_int"], ["exp_int"]))
    c.nos.append(helper.make_node("Sub", ["exp_int", c_um], ["expm1_int"]))
    c.nos.append(helper.make_node("Mul", ["p02", "expm1_int"], ["chuva_bruta"]))
    c.nos.append(helper.make_node("Mul", ["chuva_bruta", "fj_eff"], ["chuva_cal"]))
    c.nos.append(helper.make_node("Clip", ["chuva_cal", c_zero], ["chuva_mm"]))
    c.nos.append(helper.make_node("Concat", ["chuva_mm", "p02", "p2", "p10"], ["previsoes_4cabecas"], axis=1))

    return c.finalizar_e_salvar(
        f"consenso_chuva_{pesos.escala}_v1_mlp_onnx",
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", len(cols)]),
        helper.make_tensor_value_info("previsoes_4cabecas", TensorProto.FLOAT, ["batch", 4]),
        destino_onnx,
    )


def prever_consenso_chuva_onnx(
    df: pl.DataFrame,
    caminho_onnx: Path,
    *,
    escala: str,
    dsn_sentry: str | None = None,
) -> pl.DataFrame:
    """Executa inferência CPU do Consenso de Chuva 7d (`6 h` ou `24 h`) com alerta Sentry sob `WN3 = NaN`."""
    cols, _, _ = _colunas_e_indices_prec(escala)
    X = extrair_matriz_features_por_contrato(df, cols)
    wn3_nan = np.isnan(X[:, 0])
    if bool(wn3_nan.any()):
        relatar_erro_sentry(
            dsn=dsn_sentry,
            servico="aresta_pipelines",
            contexto=f"consenso_chuva_{escala}_wn3_ausente",
            erro=RuntimeWarning(
                f"WeatherNext 3 ausente em {int(wn3_nan.sum())}/{len(X)} linhas de chuva {escala}; "
                "calibração condicional e âncoras dinâmicas adaptadas no ONNX."
            ),
            nivel="warning",
        )
    saidas = inferir_sessao_onnx_cpu(caminho_onnx, X)
    modos = np.where(wn3_nan, "mlp_onnx_v1_sem_wn3", "mlp_onnx_v1_completo")
    return df.with_columns(
        pl.Series("chuva_mm", saidas[:, 0].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_0p2mm", saidas[:, 1].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_2mm", saidas[:, 2].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_10mm", saidas[:, 3].astype(np.float64), dtype=pl.Float64),
        pl.Series("modo_consenso", modos),
    )
