# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Fusão areal unificada v2 (`combinado_areal_0p10_v2`) em `MLP Residual Multi-Head ONNX`.

Substitui em corte limpo o `XGBoost Hurdle` (`com_merge` + `satelite_puro`) por um único artefato
`combinado_areal_v2_mlp_onnx.onnx` (`opset 17`, `ir_version = 9`, zero `PyTorch` e zero `XGBoost`
em produção):
- Recebe `18` entradas causais puras preservando `NaN` autêntico nos `9` canais de sensores
  (`INPE MERGE`, `PARDIG-NRT`, `NASA IMERG`, `GOES-19 GLM` e lags `t - 6 h`) + `9` canais finitos
  de contexto (`sin/cos_hora_utc`, `lat/lon`, one-hot das `5` macro-regiões — sem `sin_doy/cos_doy`);
- Embute no grafo ONNX a máscara `IsNaN`, *Temperature Scaling* e fator de Jensen condicionais a
  `IsNaN(merge_mm)` e invariantes físicos estruturais (`chuva_mm >= 0`, `0 <= p10 <= p2 <= p02 <= 1`);
- Treinado com *Structured Sensor Dropout* para absorver quedas de `INPE MERGE`, `PARDIG-NRT (404)`,
  `NASA IMERG` ou `GOES-19 GLM` no mesmo arquivo `.onnx`.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from onnx import TensorProto, helper
from sklearn.model_selection import GroupKFold

from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import (
    BlocoResidualPesos,
    ConstrutorGrafoOnnx,
    ajustar_fator_jensen,
    ajustar_preprocessamento,
    ajustar_temperatura_logits,
    auditar_artefato_onnx,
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
from aresta_pipelines.observacoes.calibracao_satelites import (
    atribuir_blocos_espaciais_0p5,
    classificar_macro_regiao,
)
from aresta_pipelines.producao.r2_sigv4 import relatar_erro_sentry

MAX_LOG_INT_FUSAO = np.float32(6.2)

COLUNAS_SENSORES_FUSAO_V2: tuple[str, ...] = (
    "merge_mm",
    "merge_lag1_mm",
    "pardig_mm",
    "pardig_lag1_mm",
    "imerg_mm",
    "imerg_lag1_mm",
    "imerg_qualidade",
    "glm_flashes_25km",
    "glm_lag1_25km",
)

COLUNAS_FEATURES_FUSAO_V2: tuple[str, ...] = COLUNAS_SENSORES_FUSAO_V2 + (
    "sin_hora_utc",
    "cos_hora_utc",
    "latitude",
    "longitude",
    "macro_N",
    "macro_NE",
    "macro_CO",
    "macro_SE",
    "macro_S",
)

LOG_MASK_FUSAO_V2 = np.array(
    [1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    dtype=np.float32,
)

LIMIARES_PROBABILIDADE_MM: tuple[tuple[str, float], ...] = (
    ("prob_chuva_0p2mm", 0.2),
    ("prob_chuva_2mm", 2.0),
    ("prob_chuva_10mm", 10.0),
)

_MAPA_MACRO_INDICE: dict[str, int] = {
    "Norte": 0,
    "Nordeste": 1,
    "Centro-Oeste": 2,
    "Sudeste": 3,
    "Sul": 4,
}


@dataclass(frozen=True)
class PesosMlpFusaoArealV2:
    """Pesos completos e independentes de framework da `MLP Residual Multi-Head ONNX v2`."""

    mediana: np.ndarray  # (18,)
    media: np.ndarray  # (18,)
    desvio: np.ndarray  # (18,)
    w_in: np.ndarray  # (36, H)
    b_in: np.ndarray  # (H,)
    ln_in_g: np.ndarray  # (H,)
    ln_in_b: np.ndarray  # (H,)
    bloco1: BlocoResidualPesos
    bloco2: BlocoResidualPesos
    w_head: np.ndarray  # (H, 4) -> [z_int, z_p02, z_p2, z_p10]
    b_head: np.ndarray  # (4,)
    temp_com_merge: np.ndarray  # (3,)
    temp_sem_merge: np.ndarray  # (3,)
    fj_com_merge: float
    fj_sem_merge: float


def extrair_matriz_features_fusao_v2(df: pl.DataFrame) -> np.ndarray:
    """Extrai matriz `float32` `(N, 18)` preservando `NaN` autêntico nos sensores ausentes."""
    n = df.height
    x = np.empty((n, len(COLUNAS_FEATURES_FUSAO_V2)), dtype=np.float32)

    for j, col in enumerate(COLUNAS_SENSORES_FUSAO_V2):
        x[:, j] = df[col].cast(pl.Float32).fill_null(float("nan")).to_numpy()

    horas = df["hora_utc_int"].cast(pl.Float64).to_numpy()
    ang = 2.0 * math.pi * (horas / 24.0)
    x[:, 9] = np.sin(ang).astype(np.float32)
    x[:, 10] = np.cos(ang).astype(np.float32)
    x[:, 11] = df["latitude"].cast(pl.Float32).to_numpy()
    x[:, 12] = df["longitude"].cast(pl.Float32).to_numpy()

    x[:, 13:18] = 0.0
    macros = [classificar_macro_regiao(u) for u in df["uf"].to_list()]
    idx_m = np.array([_MAPA_MACRO_INDICE[m] for m in macros], dtype=np.int64)
    x[np.arange(n), 13 + idx_m] = 1.0
    return x


def _aplicar_sensor_dropout(X_lote: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aplica *Structured Sensor Dropout* preservando ao menos uma fonte de chuva ativa por linha."""
    x_d = X_lote.copy()
    u = rng.random(len(x_d))
    x_d[u < 0.22, 0:2] = np.nan  # queda INPE MERGE
    x_d[(u >= 0.22) & (u < 0.32), 2:4] = np.nan  # queda PARDIG-NRT
    x_d[(u >= 0.32) & (u < 0.42), 4:7] = np.nan  # queda NASA IMERG
    x_d[(u >= 0.42) & (u < 0.54), 7:9] = np.nan  # queda GOES-19 GLM
    m_mg = (u >= 0.54) & (u < 0.60)
    x_d[m_mg, 0:2] = np.nan
    x_d[m_mg, 7:9] = np.nan
    return x_d


def _forward_bruto_numpy(X: np.ndarray, pesos: PesosMlpFusaoArealV2) -> tuple[np.ndarray, np.ndarray]:
    h_in, is_nan = preparar_entrada_isnan_numpy(
        X, pesos.mediana, pesos.media, pesos.desvio, LOG_MASK_FUSAO_V2
    )
    h, _, _ = layernorm_fwd(h_in @ pesos.w_in + pesos.b_in, pesos.ln_in_g, pesos.ln_in_b)
    h = silu(h)
    for blk in (pesos.bloco1, pesos.bloco2):
        u, _, _ = layernorm_fwd(h @ blk.w1 + blk.b1, blk.ln1_g, blk.ln1_b)
        v, _, _ = layernorm_fwd(silu(u) @ blk.w2 + blk.b2, blk.ln2_g, blk.ln2_b)
        h = silu(h + v)
    return (h @ pesos.w_head + pesos.b_head).astype(np.float32), is_nan[:, 0:1]


def forward_fusao_v2_numpy(X: np.ndarray, pesos: PesosMlpFusaoArealV2) -> np.ndarray:
    """Executa o forward calibrado de referência em NumPy retornando `[chuva_mm, p02, p2, p10]`."""
    head, merge_nan = _forward_bruto_numpy(X, pesos)
    z_int = head[:, 0:1]
    logits_3 = head[:, 1:4]

    temps = np.where(merge_nan, pesos.temp_sem_merge[None, :], pesos.temp_com_merge[None, :]).astype(np.float32)
    probs_raw = sigmoid_segura(logits_3 / temps)
    p02 = np.clip(probs_raw[:, 0:1], 0.0, 1.0)
    p2 = np.minimum(np.clip(probs_raw[:, 1:2], 0.0, 1.0), p02)
    p10 = np.minimum(np.clip(probs_raw[:, 2:3], 0.0, 1.0), p2)

    log_int = np.clip(softplus_segura(z_int), 0.0, MAX_LOG_INT_FUSAO)
    fj = np.where(merge_nan, np.float32(pesos.fj_sem_merge), np.float32(pesos.fj_com_merge))
    chuva = np.clip(p02 * np.expm1(log_int) * fj, 0.0, None).astype(np.float32)
    return np.concatenate([chuva, p02, p2, p10], axis=1).astype(np.float32)


def treinar_mlp_fusao_v2_numpy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    dim_oculta: int = 128,
    epocas: int = 20,
    tamanho_lote: int = 256,
    taxa_aprendizado: float = 3e-3,
    weight_decay: float = 3e-4,
    semente: int = 42,
) -> PesosMlpFusaoArealV2:
    """Treina a `MLP Residual Multi-Head ONNX v2` em NumPy puro com *Structured Sensor Dropout*."""
    rng = np.random.default_rng(semente)
    med, media, desvio = ajustar_preprocessamento(X_tr, LOG_MASK_FUSAO_V2)
    y_f = np.asarray(y_tr, dtype=np.float32)
    y_bins_tr = np.column_stack([(y_f >= lim).astype(np.float32) for _, lim in LIMIARES_PROBABILIDADE_MM])
    y_log_tr = np.log1p(np.clip(y_f, 0.0, None)).astype(np.float32)

    d_in = 2 * len(COLUNAS_FEATURES_FUSAO_V2)
    h_dim = dim_oculta

    def _init_w(m: int, n: int) -> np.ndarray:
        return rng.normal(0.0, math.sqrt(2.0 / m), size=(m, n)).astype(np.float32)

    params: dict[str, np.ndarray] = {
        "w_in": _init_w(d_in, h_dim),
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
        "b2_w1": _init_w(h_dim, h_dim),
        "b2_b1": np.zeros(h_dim, dtype=np.float32),
        "b2_ln1_g": np.ones(h_dim, dtype=np.float32),
        "b2_ln1_b": np.zeros(h_dim, dtype=np.float32),
        "b2_w2": _init_w(h_dim, h_dim),
        "b2_b2": np.zeros(h_dim, dtype=np.float32),
        "b2_ln2_g": np.ones(h_dim, dtype=np.float32),
        "b2_ln2_b": np.zeros(h_dim, dtype=np.float32),
        "w_head": _init_w(h_dim, 4),
        "b_head": np.zeros(4, dtype=np.float32),
    }
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    passo = 0
    n_tr = len(X_tr)

    for _ in range(epocas):
        perm = rng.permutation(n_tr)
        for ini in range(0, n_tr, tamanho_lote):
            sl = perm[ini : ini + tamanho_lote]
            xb_raw = _aplicar_sensor_dropout(X_tr[sl], rng)
            xb, _ = preparar_entrada_isnan_numpy(xb_raw, med, media, desvio, LOG_MASK_FUSAO_V2)
            yb_bins = y_bins_tr[sl]
            yb_log = y_log_tr[sl]
            nb = float(len(sl))

            z0 = xb @ params["w_in"] + params["b_in"]
            ln0, xh0, inv0 = layernorm_fwd(z0, params["ln_in_g"], params["ln_in_b"])
            h_cur = silu(ln0)

            caches = []
            for pf in ("b1", "b2"):
                z1 = h_cur @ params[f"{pf}_w1"] + params[f"{pf}_b1"]
                ln1, xh1, inv1 = layernorm_fwd(z1, params[f"{pf}_ln1_g"], params[f"{pf}_ln1_b"])
                u1 = silu(ln1)
                z2 = u1 @ params[f"{pf}_w2"] + params[f"{pf}_b2"]
                ln2, xh2, inv2 = layernorm_fwd(z2, params[f"{pf}_ln2_g"], params[f"{pf}_ln2_b"])
                soma = h_cur + ln2
                h_prox = silu(soma)
                caches.append((pf, h_cur, ln1, xh1, inv1, u1, xh2, inv2, soma))
                h_cur = h_prox

            head = h_cur @ params["w_head"] + params["b_head"]
            z_int = head[:, 0]
            logits_3 = head[:, 1:4]
            probs = sigmoid_segura(logits_3)

            d_head = np.zeros_like(head, dtype=np.float32)
            pos = yb_bins[:, 0] > 0.5
            n_pos = max(float(pos.sum()), 1.0)
            log_int = softplus_segura(z_int)
            d_head[:, 0] = np.where(pos, (log_int - yb_log) * sigmoid_segura(z_int) / n_pos, 0.0)
            d_head[:, 1:4] = (1.5 * (probs - yb_bins) / (nb * 3.0)).astype(np.float32)

            grads: dict[str, np.ndarray] = {
                "w_head": (h_cur.T @ d_head).astype(np.float32),
                "b_head": d_head.sum(axis=0).astype(np.float32),
            }
            dh = (d_head @ params["w_head"].T).astype(np.float32)

            for pf, h_in_b, ln1, xh1, inv1, u1, xh2, inv2, soma in reversed(caches):
                dsoma = dh * silu_deriv(soma)
                dz2, dg2, db2 = layernorm_bwd(dsoma, xh2, inv2, params[f"{pf}_ln2_g"])
                grads[f"{pf}_ln2_g"] = dg2
                grads[f"{pf}_ln2_b"] = db2
                grads[f"{pf}_w2"] = (u1.T @ dz2).astype(np.float32)
                grads[f"{pf}_b2"] = dz2.sum(axis=0).astype(np.float32)
                dln1 = (dz2 @ params[f"{pf}_w2"].T) * silu_deriv(ln1)
                dz1, dg1, db1 = layernorm_bwd(dln1, xh1, inv1, params[f"{pf}_ln1_g"])
                grads[f"{pf}_ln1_g"] = dg1
                grads[f"{pf}_ln1_b"] = db1
                grads[f"{pf}_w1"] = (h_in_b.T @ dz1).astype(np.float32)
                grads[f"{pf}_b1"] = dz1.sum(axis=0).astype(np.float32)
                dh = (dsoma + dz1 @ params[f"{pf}_w1"].T).astype(np.float32)

            dz0, dg0, db0 = layernorm_bwd(dh * silu_deriv(ln0), xh0, inv0, params["ln_in_g"])
            grads["ln_in_g"] = dg0
            grads["ln_in_b"] = db0
            grads["w_in"] = (xb.T @ dz0).astype(np.float32)
            grads["b_in"] = dz0.sum(axis=0).astype(np.float32)

            passo += 1
            b1_c = 1.0 - 0.9**passo
            b2_c = 1.0 - 0.999**passo
            for k, g_arr in grads.items():
                m_adam[k] = 0.9 * m_adam[k] + 0.1 * g_arr
                v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g_arr * g_arr)
                m_hat = m_adam[k] / b1_c
                v_hat = v_adam[k] / b2_c
                if k.endswith(("w_in", "w1", "w2", "w_head")):
                    params[k] *= np.float32(1.0 - taxa_aprendizado * weight_decay)
                params[k] -= np.float32(taxa_aprendizado) * (m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

    bruto = PesosMlpFusaoArealV2(
        mediana=med,
        media=media,
        desvio=desvio,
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
        bloco2=BlocoResidualPesos(
            params["b2_w1"],
            params["b2_b1"],
            params["b2_ln1_g"],
            params["b2_ln1_b"],
            params["b2_w2"],
            params["b2_b2"],
            params["b2_ln2_g"],
            params["b2_ln2_b"],
        ),
        w_head=params["w_head"],
        b_head=params["b_head"],
        temp_com_merge=np.ones(3, dtype=np.float32),
        temp_sem_merge=np.ones(3, dtype=np.float32),
        fj_com_merge=1.0,
        fj_sem_merge=1.0,
    )

    # Calibração condicional (Temperature Scaling + Jensen) em validação disjunta com e sem MERGE
    y_v = np.asarray(y_val, dtype=np.float64)
    y_v_bins = np.column_stack([(y_v >= lim).astype(np.float64) for _, lim in LIMIARES_PROBABILIDADE_MM])

    X_val_sem = X_val.copy()
    X_val_sem[:, 0:2] = np.nan

    head_com, _ = _forward_bruto_numpy(X_val, bruto)
    head_sem, _ = _forward_bruto_numpy(X_val_sem, bruto)
    t_com = np.array([ajustar_temperatura_logits(head_com[:, 1 + j], y_v_bins[:, j]) for j in range(3)], dtype=np.float32)
    t_sem = np.array([ajustar_temperatura_logits(head_sem[:, 1 + j], y_v_bins[:, j]) for j in range(3)], dtype=np.float32)

    p02_com = sigmoid_segura(head_com[:, 1] / t_com[0])
    p02_sem = sigmoid_segura(head_sem[:, 1] / t_sem[0])
    int_com = np.expm1(np.clip(softplus_segura(head_com[:, 0]), 0.0, MAX_LOG_INT_FUSAO))
    int_sem = np.expm1(np.clip(softplus_segura(head_sem[:, 0]), 0.0, MAX_LOG_INT_FUSAO))

    return PesosMlpFusaoArealV2(
        mediana=bruto.mediana,
        media=bruto.media,
        desvio=bruto.desvio,
        w_in=bruto.w_in,
        b_in=bruto.b_in,
        ln_in_g=bruto.ln_in_g,
        ln_in_b=bruto.ln_in_b,
        bloco1=bruto.bloco1,
        bloco2=bruto.bloco2,
        w_head=bruto.w_head,
        b_head=bruto.b_head,
        temp_com_merge=t_com,
        temp_sem_merge=t_sem,
        fj_com_merge=ajustar_fator_jensen(p02_com * int_com, y_v),
        fj_sem_merge=ajustar_fator_jensen(p02_sem * int_sem, y_v),
    )


def exportar_fusao_areal_v2_para_onnx(pesos: PesosMlpFusaoArealV2, destino_onnx: Path) -> Path:
    """Exporta `combinado_areal_v2_mlp_onnx.onnx` (`opset 17`, `ir_version = 9`) sem `PyTorch`."""
    c = ConstrutorGrafoOnnx()
    h_in, is_nan = c.adicionar_preprocessamento_isnan(
        "features", pesos.mediana, pesos.media, pesos.desvio, LOG_MASK_FUSAO_V2
    )

    h_cur = c.adicionar_silu(
        c.adicionar_linear_layernorm(h_in, pesos.w_in, pesos.b_in, pesos.ln_in_g, pesos.ln_in_b, "in"),
        "in",
    )
    h_cur = c.adicionar_bloco_residual(h_cur, pesos.bloco1, "b1")
    h_cur = c.adicionar_bloco_residual(h_cur, pesos.bloco2, "b2")

    wh = c.adicionar_constante("head_w", np.asarray(pesos.w_head, dtype=np.float32))
    bh = c.adicionar_constante("head_b", np.asarray(pesos.b_head, dtype=np.float32))
    c.nos.append(helper.make_node("MatMul", [h_cur, wh], ["head_mm"]))
    c.nos.append(helper.make_node("Add", ["head_mm", bh], ["head_bruto"]))

    c_ax1 = c.adicionar_constante("ax1", np.array([1], dtype=np.int64))
    c_s0 = c.adicionar_constante("s0", np.array([0], dtype=np.int64))
    c_s1 = c.adicionar_constante("s1", np.array([1], dtype=np.int64))
    c_s2 = c.adicionar_constante("s2", np.array([2], dtype=np.int64))
    c_s3 = c.adicionar_constante("s3", np.array([3], dtype=np.int64))
    c_s4 = c.adicionar_constante("s4", np.array([4], dtype=np.int64))

    c.nos.append(helper.make_node("Slice", [is_nan, c_s0, c_s1, c_ax1], ["merge_is_nan"]))
    c.nos.append(helper.make_node("Slice", ["head_bruto", c_s0, c_s1, c_ax1], ["z_int"]))
    c.nos.append(helper.make_node("Slice", ["head_bruto", c_s1, c_s4, c_ax1], ["logits_3"]))

    ct_com = c.adicionar_constante("temp_com_merge", np.asarray(pesos.temp_com_merge, dtype=np.float32))
    ct_sem = c.adicionar_constante("temp_sem_merge", np.asarray(pesos.temp_sem_merge, dtype=np.float32))
    c.nos.append(helper.make_node("Where", ["merge_is_nan", ct_sem, ct_com], ["temp_eff"]))
    c.nos.append(helper.make_node("Div", ["logits_3", "temp_eff"], ["logits_cal"]))
    c.nos.append(helper.make_node("Sigmoid", ["logits_cal"], ["probs_raw"]))

    c_zero = c.adicionar_constante("c_zero", np.array(0.0, dtype=np.float32))
    c_um = c.adicionar_constante("c_um", np.array(1.0, dtype=np.float32))
    c_max_log = c.adicionar_constante("c_max_log", np.array(float(MAX_LOG_INT_FUSAO), dtype=np.float32))

    c.nos.append(helper.make_node("Clip", ["probs_raw", c_zero, c_um], ["probs_clip"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s0, c_s1, c_ax1], ["p02"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s1, c_s2, c_ax1], ["p2_raw"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s2, c_s3, c_ax1], ["p10_raw"]))
    c.nos.append(helper.make_node("Min", ["p2_raw", "p02"], ["p2"]))
    c.nos.append(helper.make_node("Min", ["p10_raw", "p2"], ["p10"]))

    cfj_com = c.adicionar_constante("fj_com_merge", np.array(pesos.fj_com_merge, dtype=np.float32))
    cfj_sem = c.adicionar_constante("fj_sem_merge", np.array(pesos.fj_sem_merge, dtype=np.float32))
    c.nos.append(helper.make_node("Where", ["merge_is_nan", cfj_sem, cfj_com], ["fj_eff"]))
    c.nos.append(helper.make_node("Softplus", ["z_int"], ["z_int_sp"]))
    c.nos.append(helper.make_node("Clip", ["z_int_sp", c_zero, c_max_log], ["log_int"]))
    c.nos.append(helper.make_node("Exp", ["log_int"], ["exp_int"]))
    c.nos.append(helper.make_node("Sub", ["exp_int", c_um], ["expm1_int"]))
    c.nos.append(helper.make_node("Mul", ["p02", "expm1_int"], ["chuva_bruta"]))
    c.nos.append(helper.make_node("Mul", ["chuva_bruta", "fj_eff"], ["chuva_cal"]))
    c.nos.append(helper.make_node("Clip", ["chuva_cal", c_zero], ["chuva_mm"]))
    c.nos.append(helper.make_node("Concat", ["chuva_mm", "p02", "p2", "p10"], ["previsoes_4cabecas"], axis=1))

    return c.finalizar_e_salvar(
        "combinado_areal_v2_mlp_onnx",
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", len(COLUNAS_FEATURES_FUSAO_V2)]),
        helper.make_tensor_value_info("previsoes_4cabecas", TensorProto.FLOAT, ["batch", 4]),
        destino_onnx,
    )


def _metricas_chuva(y_real: np.ndarray, chuva_pred: np.ndarray) -> dict[str, float]:
    r_val = float(np.corrcoef(y_real, chuva_pred)[0, 1])
    mae_val = float(np.mean(np.abs(y_real - chuva_pred)))
    soma_real = float(np.sum(y_real))
    vies_val = float(np.sum(chuva_pred) / soma_real) if soma_real > 0.0 else 1.0
    return {
        "correlacao_r": round(r_val, 4),
        "mae_mm": round(mae_val, 4),
        "vies_multiplicativo": round(vies_val, 4),
    }


def _anexar_saidas_fusao(df: pl.DataFrame, saidas: np.ndarray, modo: str | np.ndarray) -> pl.DataFrame:
    col_modo = pl.lit(modo).alias("modo_fusao") if isinstance(modo, str) else pl.Series("modo_fusao", modo)
    return df.with_columns(
        pl.Series("chuva_mm", saidas[:, 0].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_0p2mm", saidas[:, 1].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_2mm", saidas[:, 2].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_10mm", saidas[:, 3].astype(np.float64), dtype=pl.Float64),
        col_modo,
    )


def treinar_fusao_areal_v2_5fold(
    df: pl.DataFrame,
    dir_modelos: Path,
    *,
    n_splits: int = 5,
    dim_oculta: int = 128,
    epocas: int = 20,
    embargo_dias: int = 2,
    semente: int = 42,
) -> dict[str, Any]:
    """Valida a `MLP ONNX v2` em 5-Fold Espacial + Espaço-Temporal (`±embargo`) e exporta o `.onnx` único."""
    X = extrair_matriz_features_fusao_v2(df)
    y = df["chuva_obs_mm"].cast(pl.Float64).to_numpy()
    blocos = atribuir_blocos_espaciais_0p5(df["latitude"].to_numpy(), df["longitude"].to_numpy())

    # 1. Validação 5-Fold Espacial (materializa OOF 100% sem lacunas nos modos completo e MERGE=NaN)
    gkf = GroupKFold(n_splits=n_splits)
    oof_com = np.zeros((len(X), 4), dtype=np.float32)
    oof_sem = np.zeros((len(X), 4), dtype=np.float32)
    for k, (idx_tr, idx_va) in enumerate(gkf.split(X, y, groups=blocos)):
        pesos_k = treinar_mlp_fusao_v2_numpy(
            X[idx_tr], y[idx_tr], X[idx_va], y[idx_va], dim_oculta=dim_oculta, epocas=epocas, semente=semente + k
        )
        oof_com[idx_va] = forward_fusao_v2_numpy(X[idx_va], pesos_k)
        X_va_sem = X[idx_va].copy()
        X_va_sem[:, 0:2] = np.nan
        oof_sem[idx_va] = forward_fusao_v2_numpy(X_va_sem, pesos_k)

    # 2. Auditoria 5-Fold Espaço-Temporal Estrita (±embargo_dias)
    ts_s = df["bloco_6h_utc"].dt.epoch("s").to_numpy().astype(np.float64)
    splits_et = gerar_splits_espaco_temporais(
        df["latitude"].to_numpy(),
        df["longitude"].to_numpy(),
        ts_s,
        n_folds=n_splits,
        embargo_dias=embargo_dias,
    )
    et_obs_list: list[np.ndarray] = []
    et_pred_list: list[np.ndarray] = []
    for k, (m_tr, m_va) in enumerate(splits_et):
        pesos_et = treinar_mlp_fusao_v2_numpy(
            X[m_tr], y[m_tr], X[m_va], y[m_va], dim_oculta=dim_oculta, epocas=epocas, semente=semente + 100 + k
        )
        et_obs_list.append(y[m_va])
        et_pred_list.append(forward_fusao_v2_numpy(X[m_va], pesos_et)[:, 0])

    # 3. Modelo operacional único final (validação espacial disjunta do fold 0 para calibração limpa)
    idx_tr_f, idx_cal_f = next(iter(gkf.split(X, y, groups=blocos)))
    pesos_final = treinar_mlp_fusao_v2_numpy(
        X[idx_tr_f], y[idx_tr_f], X[idx_cal_f], y[idx_cal_f], dim_oculta=dim_oculta, epocas=epocas, semente=semente
    )
    caminho_onnx = exportar_fusao_areal_v2_para_onnx(
        pesos_final, dir_modelos / "combinado_areal_v2_mlp_onnx.onnx"
    )
    X_aud = np.vstack([X[: min(len(X), 64)], np.where(np.arange(18)[None, :] < 2, np.nan, X[: min(len(X), 32)])])
    auditoria = auditar_artefato_onnx(caminho_onnx, X_aud, forward_fusao_v2_numpy(X_aud, pesos_final))

    metricas_oof = {
        "completo": _metricas_chuva(y, oof_com[:, 0]),
        "sem_merge": _metricas_chuva(y, oof_sem[:, 0]),
        "espaco_temporal": _metricas_chuva(np.concatenate(et_obs_list), np.concatenate(et_pred_list)),
    }
    manifesto = {
        "versao": "combinado_areal_v2_mlp_onnx",
        "features": list(COLUNAS_FEATURES_FUSAO_V2),
        "metricas_oof": metricas_oof,
        "auditoria_onnx": {
            "tamanho_bytes": auditoria.tamanho_bytes,
            "contem_isnan": auditoria.contem_isnan,
            "erro_max_paridade": auditoria.erro_max_paridade,
            "latencia_ms_p50": round(auditoria.latencia_ms_p50, 4),
            "total_nao_finitos": auditoria.total_nao_finitos,
        },
    }
    arq_man = dir_modelos / "manifesto.json"
    tmp_man = dir_modelos / "manifesto.tmp.json"
    tmp_man.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_man, arq_man)

    return {
        "oof_completo": _anexar_saidas_fusao(df, oof_com, "mlp_residual_onnx_v2"),
        "oof_sem_merge": _anexar_saidas_fusao(df, oof_sem, "mlp_onnx_v2_sem_merge"),
        "caminho_onnx": str(caminho_onnx),
        "metricas_oof": metricas_oof,
        "auditoria_onnx": manifesto["auditoria_onnx"],
    }


def prever_fusao_operacional_onnx(
    df: pl.DataFrame,
    caminho_onnx: Path,
    *,
    dsn_sentry: str | None = None,
) -> pl.DataFrame:
    """Executa inferência CPU unificada no `.onnx` único, reportando ao Sentry se `INPE MERGE` faltar."""
    X = extrair_matriz_features_fusao_v2(df)
    merge_nan = np.isnan(X[:, 0])
    if bool(merge_nan.any()):
        relatar_erro_sentry(
            dsn=dsn_sentry,
            servico="aresta_pipelines",
            contexto="fallback_merge_ausente_onnx_v2",
            erro=RuntimeWarning(
                f"INPE MERGE ausente em {int(merge_nan.sum())}/{len(X)} linhas; "
                "inferência adaptada nativamente via máscara IsNaN no ONNX v2."
            ),
            nivel="warning",
        )
    saidas = inferir_sessao_onnx_cpu(caminho_onnx, X)
    modos = np.where(merge_nan, "mlp_onnx_v2_sem_merge", "mlp_residual_onnx_v2")
    return _anexar_saidas_fusao(df, saidas, modos)
