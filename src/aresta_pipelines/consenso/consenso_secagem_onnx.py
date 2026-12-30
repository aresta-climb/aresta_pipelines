# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Consenso Unificado de Secagem 7d v1 (`MLP Wide & Deep Multi-Head ONNX`, `opset 17`).

Funde os `12` pilares meteorológicos canônicos em um único artefato ONNX (`features [batch, 86]`
→ `secagem_t_td_w_rad [batch, 4]` = `[T, Td, Vento, Rad_3h]`) sem dependência de `PyTorch`,
`XGBoost` ou `LightGBM` em produção:
- Âncoras físicas dinâmicas (`T - 6,5·dz`, `Td - 3,2·dz`, `W`, `Rad`) ponderadas por precisão
  e re-normalizadas dentro do grafo ONNX sobre os modelos vivos (`~IsNaN`);
- Ramo linear *Wide* sem clipping (extrapolação física de lapse-rate em alta montanha `|Δz| ≥ 400 m`)
  combinado ao backbone residual *Deep*;
- Invariantes físicos estruturais garantidos no grafo ONNX (`Td <= T`, `W >= 0`, `0 <= Rad <= TOA`);
- Derivação exata de `UR` e `VPD` via Magnus-Tetens e observabilidade Sentry sob `WeatherNext 3 = NaN`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from onnx import TensorProto, helper

from aresta_pipelines.consenso.pilares_canonicos import (
    COLUNAS_SECAGEM_86,
    IDX_COLUNAS_SECAGEM_POR_PILAR,
    MAPA_DZ_POR_PILAR_SECAGEM,
    PILARES_SECAGEM_ORDEM,
    calcular_ur_e_vpd_magnus,
    extrair_matriz_features_por_contrato,
)
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import (
    BlocoResidualPesos,
    ConstrutorGrafoOnnx,
    ajustar_preprocessamento,
    auditar_artefato_onnx,
    inferir_sessao_onnx_cpu,
    layernorm_bwd,
    layernorm_fwd,
    preparar_entrada_isnan_numpy,
    silu,
    silu_deriv,
)
from aresta_pipelines.producao.r2_sigv4 import relatar_erro_sentry

_IDX = {c: i for i, c in enumerate(COLUNAS_SECAGEM_86)}
_IDX_T = tuple(_IDX[f"{m}_t"] for m in PILARES_SECAGEM_ORDEM)
_IDX_DZ_T = tuple(_IDX[MAPA_DZ_POR_PILAR_SECAGEM[m]] for m in PILARES_SECAGEM_ORDEM)
_IDX_TD = tuple(_IDX[f"{m}_td"] for m in PILARES_SECAGEM_ORDEM if f"{m}_td" in _IDX)
_IDX_DZ_TD = tuple(_IDX[MAPA_DZ_POR_PILAR_SECAGEM[m]] for m in PILARES_SECAGEM_ORDEM if f"{m}_td" in _IDX)
_IDX_W = tuple(_IDX[f"{m}_w"] for m in PILARES_SECAGEM_ORDEM)
_IDX_RAD = tuple(_IDX[f"{m}_rad"] for m in PILARES_SECAGEM_ORDEM if f"{m}_rad" in _IDX)
_IDX_TOA = _IDX["rad_toa_3h"]
_LOG_MASK_SECAGEM = np.zeros(len(COLUNAS_SECAGEM_86), dtype=np.float32)
_EPS_W = np.float32(1e-6)


@dataclass(frozen=True)
class PesosMlpSecagemWideDeep:
    """Pesos independentes de framework do Consenso de Secagem 7d (`MLP Wide & Deep ONNX`)."""

    mediana: np.ndarray  # (86,)
    media: np.ndarray  # (86,)
    desvio: np.ndarray  # (86,)
    logits_t: np.ndarray  # (12,)
    logits_td: np.ndarray  # (10,)
    logits_w: np.ndarray  # (12,)
    logits_rad: np.ndarray  # (9,)
    w_wide: np.ndarray  # (176, 4)
    b_wide: np.ndarray  # (4,)
    w_in: np.ndarray  # (176, H)
    b_in: np.ndarray  # (H,)
    ln_in_g: np.ndarray  # (H,)
    ln_in_b: np.ndarray  # (H,)
    bloco1: BlocoResidualPesos
    w_deep: np.ndarray  # (H, 4)
    b_deep: np.ndarray  # (4,)


def _ancora_ajustada_numpy(
    vals: np.ndarray,
    logits: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    valido = ~np.isnan(vals)
    vf = valido.astype(np.float32)
    z = np.where(valido, vals, np.float32(0.0))
    w_base = np.exp(logits - np.max(logits)).astype(np.float32)[None, :]
    w_eff = w_base * vf
    sw = w_eff.sum(axis=1, keepdims=True)
    media = (z * w_eff).sum(axis=1, keepdims=True) / np.maximum(sw, _EPS_W)
    return np.where(sw > _EPS_W, media, fallback).astype(np.float32)


def _calcular_ancoras_secagem_numpy(
    X: np.ndarray,
    logits_t: np.ndarray,
    logits_td: np.ndarray,
    logits_w: np.ndarray,
    logits_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    toa = np.clip(np.where(np.isnan(X[:, _IDX_TOA : _IDX_TOA + 1]), 0.0, X[:, _IDX_TOA : _IDX_TOA + 1]), 0.0, None)
    t_alt = X[:, list(_IDX_T)] - np.float32(6.5) * np.where(
        np.isnan(X[:, list(_IDX_DZ_T)]), np.float32(0.0), X[:, list(_IDX_DZ_T)]
    )
    td_alt = X[:, list(_IDX_TD)] - np.float32(3.2) * np.where(
        np.isnan(X[:, list(_IDX_DZ_TD)]), np.float32(0.0), X[:, list(_IDX_DZ_TD)]
    )
    w_raw = np.where(np.isnan(X[:, list(_IDX_W)]), np.nan, np.clip(X[:, list(_IDX_W)], 0.0, None))
    rad_raw = np.where(np.isnan(X[:, list(_IDX_RAD)]), np.nan, np.clip(X[:, list(_IDX_RAD)], 0.0, None))

    t_anc = _ancora_ajustada_numpy(t_alt, logits_t, np.full((len(X), 1), 22.0, dtype=np.float32))
    td_anc = _ancora_ajustada_numpy(td_alt, logits_td, (t_anc - np.float32(5.0)).astype(np.float32))
    w_anc = _ancora_ajustada_numpy(w_raw, logits_w, np.full((len(X), 1), 2.0, dtype=np.float32))
    rad_anc = _ancora_ajustada_numpy(rad_raw, logits_rad, (np.float32(0.35) * toa).astype(np.float32))
    return np.concatenate([t_anc, td_anc, w_anc, rad_anc], axis=1).astype(np.float32), toa.astype(np.float32)


def forward_consenso_secagem_numpy(X: np.ndarray, pesos: PesosMlpSecagemWideDeep) -> np.ndarray:
    """Executa o forward de referência em NumPy com garantias físicas `[T, Td, W, Rad_3h]`."""
    X_f = np.asarray(X, dtype=np.float32)
    h_prep, _ = preparar_entrada_isnan_numpy(X_f, pesos.mediana, pesos.media, pesos.desvio, _LOG_MASK_SECAGEM)
    ancs, toa = _calcular_ancoras_secagem_numpy(
        X_f, pesos.logits_t, pesos.logits_td, pesos.logits_w, pesos.logits_rad
    )
    h_all = np.concatenate([h_prep, ancs], axis=1)

    delta_wide = h_all @ pesos.w_wide + pesos.b_wide
    h0, _, _ = layernorm_fwd(h_all @ pesos.w_in + pesos.b_in, pesos.ln_in_g, pesos.ln_in_b)
    h0 = silu(h0)
    u, _, _ = layernorm_fwd(h0 @ pesos.bloco1.w1 + pesos.bloco1.b1, pesos.bloco1.ln1_g, pesos.bloco1.ln1_b)
    v, _, _ = layernorm_fwd(silu(u) @ pesos.bloco1.w2 + pesos.bloco1.b2, pesos.bloco1.ln2_g, pesos.bloco1.ln2_b)
    h1 = silu(h0 + v)
    delta_deep = h1 @ pesos.w_deep + pesos.b_deep

    bruto = ancs + delta_wide + delta_deep
    t_out = bruto[:, 0:1]
    td_out = np.minimum(bruto[:, 1:2], t_out)
    w_out = np.clip(bruto[:, 2:3], 0.0, None)
    rad_out = np.minimum(np.clip(bruto[:, 3:4], 0.0, None), toa)
    return np.concatenate([t_out, td_out, w_out, rad_out], axis=1).astype(np.float32)


def _aplicar_model_dropout_secagem(X_lote: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x_d = X_lote.copy()
    u = rng.random(len(x_d))
    x_d[np.ix_(u < 0.20, IDX_COLUNAS_SECAGEM_POR_PILAR["wn3"])] = np.nan
    m_fam = (u >= 0.20) & (u < 0.28)
    x_d[np.ix_(m_fam, IDX_COLUNAS_SECAGEM_POR_PILAR["aicon"] + IDX_COLUNAS_SECAGEM_POR_PILAR["icon"])] = np.nan
    m_rand = (u >= 0.28) & (u < 0.42)
    x_d[np.ix_(m_rand, IDX_COLUNAS_SECAGEM_POR_PILAR["ifs"])] = np.nan
    return x_d


def treinar_consenso_secagem_numpy(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    M_tr: np.ndarray,
    *,
    dim_oculta: int = 64,
    epocas: int = 16,
    tamanho_lote: int = 128,
    taxa_aprendizado: float = 3e-3,
    weight_decay: float = 3e-4,
    semente: int = 42,
) -> PesosMlpSecagemWideDeep:
    """Treina o Consenso de Secagem 7d (`MLP Wide & Deep`) em NumPy puro com *Structured Dropout*."""
    rng = np.random.default_rng(semente)
    X_f = np.asarray(X_tr, dtype=np.float32)
    Y_f = np.asarray(Y_tr, dtype=np.float32)
    M_f = np.asarray(M_tr, dtype=np.float32)
    med, media, desvio = ajustar_preprocessamento(X_f, _LOG_MASK_SECAGEM)

    logits_t = np.zeros(len(_IDX_T), dtype=np.float32)
    logits_td = np.zeros(len(_IDX_TD), dtype=np.float32)
    logits_w = np.zeros(len(_IDX_W), dtype=np.float32)
    logits_rad = np.zeros(len(_IDX_RAD), dtype=np.float32)

    d_all = 2 * len(COLUNAS_SECAGEM_86) + 4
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
    escalas_perda = np.array([1.0, 1.25, 1.8, 1.0 / 85.0], dtype=np.float32)[None, :]
    passo = 0

    for _ in range(epocas):
        perm = rng.permutation(len(X_f))
        for ini in range(0, len(X_f), tamanho_lote):
            sl = perm[ini : ini + tamanho_lote]
            xb_raw = _aplicar_model_dropout_secagem(X_f[sl], rng)
            h_prep, _ = preparar_entrada_isnan_numpy(xb_raw, med, media, desvio, _LOG_MASK_SECAGEM)
            ancs, _ = _calcular_ancoras_secagem_numpy(xb_raw, logits_t, logits_td, logits_w, logits_rad)
            h_all = np.concatenate([h_prep, ancs], axis=1)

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

            pred = ancs + (h_all @ params["w_wide"] + params["b_wide"]) + (h1 @ params["w_deep"] + params["b_deep"])
            diff = pred - Y_f[sl]
            # Perda Huber suave ponderada por disponibilidade real M_f
            d_pred = (np.clip(diff, -2.0, 2.0) * M_f[sl] * escalas_perda / max(float(len(sl)), 1.0)).astype(
                np.float32
            )

            grads: dict[str, np.ndarray] = {
                "w_wide": (h_all.T @ d_pred).astype(np.float32),
                "b_wide": d_pred.sum(axis=0).astype(np.float32),
                "w_deep": (h1.T @ d_pred).astype(np.float32),
                "b_deep": d_pred.sum(axis=0).astype(np.float32),
            }
            dh1 = (d_pred @ params["w_deep"].T).astype(np.float32)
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

    return PesosMlpSecagemWideDeep(
        mediana=med,
        media=media,
        desvio=desvio,
        logits_t=logits_t,
        logits_td=logits_td,
        logits_w=logits_w,
        logits_rad=logits_rad,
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
    )


def _add_ancora_com_fallback_tensor(
    c: ConstrutorGrafoOnnx,
    entrada_vals: str,
    logits: np.ndarray,
    fallback_nome: str,
    prefixo: str,
) -> str:
    w_base = np.exp(logits - np.max(logits)).astype(np.float32)[None, :]
    cw = c.adicionar_constante(f"{prefixo}_w", w_base)
    c0 = c.adicionar_constante(f"{prefixo}_0", np.array(0.0, dtype=np.float32))
    ceps = c.adicionar_constante(f"{prefixo}_eps", np.array(float(_EPS_W), dtype=np.float32))
    cax = c.adicionar_constante(f"{prefixo}_ax1", np.array([1], dtype=np.int64))

    m_nan = f"{prefixo}_nan"
    m_val = f"{prefixo}_val"
    vf = f"{prefixo}_vf"
    vz = f"{prefixo}_vz"
    weff = f"{prefixo}_weff"
    sw = f"{prefixo}_sw"
    prod = f"{prefixo}_prod"
    num = f"{prefixo}_num"
    vivo = f"{prefixo}_vivo"
    den = f"{prefixo}_den"
    med = f"{prefixo}_med"
    out = f"{prefixo}_out"

    c.nos.append(helper.make_node("IsNaN", [entrada_vals], [m_nan]))
    c.nos.append(helper.make_node("Not", [m_nan], [m_val]))
    c.nos.append(helper.make_node("Cast", [m_val], [vf], to=TensorProto.FLOAT))
    c.nos.append(helper.make_node("Where", [m_nan, c0, entrada_vals], [vz]))
    c.nos.append(helper.make_node("Mul", [cw, vf], [weff]))
    c.nos.append(helper.make_node("ReduceSum", [weff, cax], [sw], keepdims=1))
    c.nos.append(helper.make_node("Mul", [vz, weff], [prod]))
    c.nos.append(helper.make_node("ReduceSum", [prod, cax], [num], keepdims=1))
    c.nos.append(helper.make_node("Greater", [sw, ceps], [vivo]))
    c.nos.append(helper.make_node("Max", [sw, ceps], [den]))
    c.nos.append(helper.make_node("Div", [num, den], [med]))
    c.nos.append(helper.make_node("Where", [vivo, med, fallback_nome], [out]))
    return out


def exportar_consenso_secagem_para_onnx(pesos: PesosMlpSecagemWideDeep, destino_onnx: Path) -> Path:
    """Exporta `consenso_secagem_v1_mlp_onnx.onnx` (`opset 17`, `ir_version = 9`) sem `PyTorch`."""
    c = ConstrutorGrafoOnnx()
    h_prep, _ = c.adicionar_preprocessamento_isnan(
        "features", pesos.mediana, pesos.media, pesos.desvio, _LOG_MASK_SECAGEM
    )

    c0 = c.adicionar_constante("sec_zero", np.array(0.0, dtype=np.float32))
    c_65 = c.adicionar_constante("sec_lapse_t", np.array(6.5, dtype=np.float32))
    c_32 = c.adicionar_constante("sec_lapse_td", np.array(3.2, dtype=np.float32))
    c_22 = c.adicionar_constante("sec_fb_t", np.array(22.0, dtype=np.float32))
    c_5 = c.adicionar_constante("sec_fb_td_diff", np.array(5.0, dtype=np.float32))
    c_2 = c.adicionar_constante("sec_fb_w", np.array(2.0, dtype=np.float32))
    c_035 = c.adicionar_constante("sec_fb_rad_frac", np.array(0.35, dtype=np.float32))

    # TOA seguro (>= 0)
    c_idx_toa = c.adicionar_constante("idx_toa", np.array([_IDX_TOA], dtype=np.int64))
    c.nos.append(helper.make_node("Gather", ["features", c_idx_toa], ["toa_raw"], axis=1))
    c.nos.append(helper.make_node("IsNaN", ["toa_raw"], ["toa_nan"]))
    c.nos.append(helper.make_node("Where", ["toa_nan", c0, "toa_raw"], ["toa_z"]))
    c.nos.append(helper.make_node("Clip", ["toa_z", c0], ["toa_pos"]))

    # Âncora T (-6,5 °C/km)
    c_it = c.adicionar_constante("idx_t", np.array(_IDX_T, dtype=np.int64))
    c_idzt = c.adicionar_constante("idx_dzt", np.array(_IDX_DZ_T, dtype=np.int64))
    c.nos.append(helper.make_node("Gather", ["features", c_it], ["t_raw"], axis=1))
    c.nos.append(helper.make_node("Gather", ["features", c_idzt], ["dzt_raw"], axis=1))
    c.nos.append(helper.make_node("IsNaN", ["dzt_raw"], ["dzt_nan"]))
    c.nos.append(helper.make_node("Where", ["dzt_nan", c0, "dzt_raw"], ["dzt_z"]))
    c.nos.append(helper.make_node("Mul", [c_65, "dzt_z"], ["t_shift"]))
    c.nos.append(helper.make_node("Sub", ["t_raw", "t_shift"], ["t_alt"]))
    t_anc = _add_ancora_com_fallback_tensor(c, "t_alt", pesos.logits_t, c_22, "anc_t")

    # Âncora Td (-3,2 °C/km, fallback t_anc - 5,0)
    c_itd = c.adicionar_constante("idx_td", np.array(_IDX_TD, dtype=np.int64))
    c_idztd = c.adicionar_constante("idx_dztd", np.array(_IDX_DZ_TD, dtype=np.int64))
    c.nos.append(helper.make_node("Gather", ["features", c_itd], ["td_raw"], axis=1))
    c.nos.append(helper.make_node("Gather", ["features", c_idztd], ["dztd_raw"], axis=1))
    c.nos.append(helper.make_node("IsNaN", ["dztd_raw"], ["dztd_nan"]))
    c.nos.append(helper.make_node("Where", ["dztd_nan", c0, "dztd_raw"], ["dztd_z"]))
    c.nos.append(helper.make_node("Mul", [c_32, "dztd_z"], ["td_shift"]))
    c.nos.append(helper.make_node("Sub", ["td_raw", "td_shift"], ["td_alt"]))
    c.nos.append(helper.make_node("Sub", [t_anc, c_5], ["td_fb"]))
    td_anc = _add_ancora_com_fallback_tensor(c, "td_alt", pesos.logits_td, "td_fb", "anc_td")

    # Âncora Vento e Radiação 3h
    c_iw = c.adicionar_constante("idx_w", np.array(_IDX_W, dtype=np.int64))
    c.nos.append(helper.make_node("Gather", ["features", c_iw], ["w_raw"], axis=1))
    c.nos.append(helper.make_node("Clip", ["w_raw", c0], ["w_pos"]))
    w_anc = _add_ancora_com_fallback_tensor(c, "w_pos", pesos.logits_w, c_2, "anc_w")

    c_ir = c.adicionar_constante("idx_rad", np.array(_IDX_RAD, dtype=np.int64))
    c.nos.append(helper.make_node("Gather", ["features", c_ir], ["rad_raw"], axis=1))
    c.nos.append(helper.make_node("Clip", ["rad_raw", c0], ["rad_pos"]))
    c.nos.append(helper.make_node("Mul", [c_035, "toa_pos"], ["rad_fb"]))
    rad_anc = _add_ancora_com_fallback_tensor(c, "rad_pos", pesos.logits_rad, "rad_fb", "anc_rad")

    c.nos.append(helper.make_node("Concat", [t_anc, td_anc, w_anc, rad_anc], ["ancs"], axis=1))
    c.nos.append(helper.make_node("Concat", [h_prep, "ancs"], ["h_all"], axis=1))

    # Ramo linear Wide (sem clipping) + Ramo residual Deep
    ww = c.adicionar_constante("wide_w", np.asarray(pesos.w_wide, dtype=np.float32))
    bw = c.adicionar_constante("wide_b", np.asarray(pesos.b_wide, dtype=np.float32))
    c.nos.append(helper.make_node("MatMul", ["h_all", ww], ["wide_mm"]))
    c.nos.append(helper.make_node("Add", ["wide_mm", bw], ["delta_wide"]))

    h0 = c.adicionar_silu(
        c.adicionar_linear_layernorm("h_all", pesos.w_in, pesos.b_in, pesos.ln_in_g, pesos.ln_in_b, "in"), "in"
    )
    h1 = c.adicionar_bloco_residual(h0, pesos.bloco1, "b1")
    wd = c.adicionar_constante("deep_w", np.asarray(pesos.w_deep, dtype=np.float32))
    bd = c.adicionar_constante("deep_b", np.asarray(pesos.b_deep, dtype=np.float32))
    c.nos.append(helper.make_node("MatMul", [h1, wd], ["deep_mm"]))
    c.nos.append(helper.make_node("Add", ["deep_mm", bd], ["delta_deep"]))

    c.nos.append(helper.make_node("Add", ["ancs", "delta_wide"], ["bruto_w"]))
    c.nos.append(helper.make_node("Add", ["bruto_w", "delta_deep"], ["bruto"]))

    # Invariantes físicos estruturais no grafo: Td <= T, W >= 0, 0 <= Rad <= TOA
    c_ax1 = c.adicionar_constante("ax1", np.array([1], dtype=np.int64))
    c_s0 = c.adicionar_constante("s0", np.array([0], dtype=np.int64))
    c_s1 = c.adicionar_constante("s1", np.array([1], dtype=np.int64))
    c_s2 = c.adicionar_constante("s2", np.array([2], dtype=np.int64))
    c_s3 = c.adicionar_constante("s3", np.array([3], dtype=np.int64))
    c_s4 = c.adicionar_constante("s4", np.array([4], dtype=np.int64))

    c.nos.append(helper.make_node("Slice", ["bruto", c_s0, c_s1, c_ax1], ["t_out"]))
    c.nos.append(helper.make_node("Slice", ["bruto", c_s1, c_s2, c_ax1], ["td_bruto"]))
    c.nos.append(helper.make_node("Slice", ["bruto", c_s2, c_s3, c_ax1], ["w_bruto"]))
    c.nos.append(helper.make_node("Slice", ["bruto", c_s3, c_s4, c_ax1], ["rad_bruto"]))

    c.nos.append(helper.make_node("Min", ["td_bruto", "t_out"], ["td_out"]))
    c.nos.append(helper.make_node("Clip", ["w_bruto", c0], ["w_out"]))
    c.nos.append(helper.make_node("Clip", ["rad_bruto", c0], ["rad_pos_out"]))
    c.nos.append(helper.make_node("Min", ["rad_pos_out", "toa_pos"], ["rad_out"]))
    c.nos.append(
        helper.make_node("Concat", ["t_out", "td_out", "w_out", "rad_out"], ["secagem_t_td_w_rad"], axis=1)
    )

    return c.finalizar_e_salvar(
        "consenso_secagem_v1_mlp_onnx",
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", len(COLUNAS_SECAGEM_86)]),
        helper.make_tensor_value_info("secagem_t_td_w_rad", TensorProto.FLOAT, ["batch", 4]),
        destino_onnx,
    )


def prever_consenso_secagem_onnx(
    df: pl.DataFrame,
    caminho_onnx: Path,
    *,
    dsn_sentry: str | None = None,
) -> pl.DataFrame:
    """Executa inferência CPU do Consenso de Secagem 7d (derivando `UR` e `VPD` via Magnus)."""
    X = extrair_matriz_features_por_contrato(df, COLUNAS_SECAGEM_86)
    wn3_nan = np.isnan(X[:, 0])
    if bool(wn3_nan.any()):
        relatar_erro_sentry(
            dsn=dsn_sentry,
            servico="aresta_pipelines",
            contexto="consenso_secagem_wn3_ausente",
            erro=RuntimeWarning(
                f"WeatherNext 3 ausente em {int(wn3_nan.sum())}/{len(X)} linhas de secagem; "
                "âncoras dinâmicas adaptadas nativamente via IsNaN no ONNX."
            ),
            nivel="warning",
        )
    saidas = inferir_sessao_onnx_cpu(caminho_onnx, X)
    t_out = saidas[:, 0].astype(np.float64)
    td_out = saidas[:, 1].astype(np.float64)
    w_out = saidas[:, 2].astype(np.float64)
    rad_out = saidas[:, 3].astype(np.float64)
    ur_out, vpd_out = calcular_ur_e_vpd_magnus(t_out, td_out)
    modos = np.where(wn3_nan, "mlp_onnx_v1_sem_wn3", "mlp_onnx_v1_completo")
    return df.with_columns(
        pl.Series("temp_c", t_out, dtype=pl.Float64),
        pl.Series("ponto_orvalho_c", td_out, dtype=pl.Float64),
        pl.Series("vento_ms", w_out, dtype=pl.Float64),
        pl.Series("radiacao_3h_wm2", rad_out, dtype=pl.Float64),
        pl.Series("umidade_rel_pct", ur_out, dtype=pl.Float64),
        pl.Series("vpd_kpa", vpd_out, dtype=pl.Float64),
        pl.Series("modo_consenso", modos),
    )


__all__ = [
    "PesosMlpSecagemWideDeep",
    "auditar_artefato_onnx",
    "exportar_consenso_secagem_para_onnx",
    "forward_consenso_secagem_numpy",
    "prever_consenso_secagem_onnx",
    "treinar_consenso_secagem_numpy",
]
