# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""MLP Wide & Deep Residual Multi-Head ONNX v2 (`opset 17`) para Previsão de Raios 7d.

Prevê simultaneamente os 3 alvos de segurança elétrica para escalada em um único grafo ONNX
compacto (`~403 KB`, `96` entradas brutas dos `12` pilares canônicos + `ifs025` CAPE, zero
`PyTorch` em produção):
- Cabeça 0: `prob_raio_25km_n2` (`P(raio <= 25 km, N >= 2)`);
- Cabeça 1: `prob_raio_15km_n2` (`P(raio <= 15 km, N >= 2)`);
- Cabeça 2: `prob_tempestade_forte_25km_n10` (`P(raio <= 25 km, N >= 10)`).

Invariantes garantidos estruturalmente dentro do grafo ONNX:
- Máscara `IsNaN` explícita + âncoras dinâmicas ponderadas por precisão (`log1p(CAPE)`, `log1p(prec)`);
- *Temperature Scaling* condicional a `IsNaN(wn3_chuva_sum)` (`T_com_wn3` vs `T_sem_wn3`);
- Inclusão física de conjuntos garantida via `Min`: `0 <= p15 <= p25 <= 1` e `0 <= p10 <= p25 <= 1`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from onnx import TensorProto, helper

from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import (
    BlocoResidualPesos,
    ConstrutorGrafoOnnx,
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
)
from aresta_pipelines.producao.r2_sigv4 import relatar_erro_sentry
from aresta_pipelines.raios.features_raios_7d import (
    COLUNAS_FEATURES_RAIOS_7D_V2,
    IDX_CAPE_RAIOS_V2,
    IDX_FONTES_RAIOS_V2,
    IDX_PREC_RAIOS_V2,
    extrair_matriz_features_raios_v2,
    mascara_log1p_features_raios_v2,
)

_LOG_MASK_V2 = mascara_log1p_features_raios_v2()


@dataclass(frozen=True)
class PesosMlpRaiosMultiHeadV2:
    """Estado completo e independente de framework da `MLP Wide & Deep Multi-Head ONNX v2`."""

    mediana: np.ndarray  # (96,)
    media: np.ndarray  # (96,)
    desvio: np.ndarray  # (96,)
    logits_anc_cape: np.ndarray  # (5,)
    logits_anc_prec: np.ndarray  # (13,)
    w_wide: np.ndarray  # (196, 3)
    b_wide: np.ndarray  # (3,)
    w_in: np.ndarray  # (196, H)
    b_in: np.ndarray  # (H,)
    ln_in_g: np.ndarray  # (H,)
    ln_in_b: np.ndarray  # (H,)
    bloco1: BlocoResidualPesos
    bloco2: BlocoResidualPesos
    w_head: np.ndarray  # (H, 3)
    b_head: np.ndarray  # (3,)
    temp_com_wn3: np.ndarray  # (3,) > 0
    temp_sem_wn3: np.ndarray  # (3,) > 0


def _montar_vetor_rede_numpy(
    X: np.ndarray,
    mediana: np.ndarray,
    media: np.ndarray,
    desvio: np.ndarray,
    logits_anc_cape: np.ndarray,
    logits_anc_prec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    X_f = np.asarray(X, dtype=np.float32)
    h_prep, is_nan = preparar_entrada_isnan_numpy(X_f, mediana, media, desvio, _LOG_MASK_V2)
    anc_c, nv_c = calcular_ancora_dinamica_numpy(
        X_f, IDX_CAPE_RAIOS_V2, logits_anc_cape, fallback_escalar=0.0, aplicar_log1p=True
    )
    anc_p, nv_p = calcular_ancora_dinamica_numpy(
        X_f, IDX_PREC_RAIOS_V2, logits_anc_prec, fallback_escalar=0.0, aplicar_log1p=True
    )
    h_all = np.concatenate([h_prep, anc_c[:, None], nv_c[:, None], anc_p[:, None], nv_p[:, None]], axis=1)
    return h_all.astype(np.float32), is_nan[:, 0:1]


def _forward_logits_v2_numpy(X: np.ndarray, pesos: PesosMlpRaiosMultiHeadV2) -> tuple[np.ndarray, np.ndarray]:
    h_all, wn3_nan = _montar_vetor_rede_numpy(
        X, pesos.mediana, pesos.media, pesos.desvio, pesos.logits_anc_cape, pesos.logits_anc_prec
    )
    wide = h_all @ pesos.w_wide + pesos.b_wide
    h, _, _ = layernorm_fwd(h_all @ pesos.w_in + pesos.b_in, pesos.ln_in_g, pesos.ln_in_b)
    h = silu(h)
    for blk in (pesos.bloco1, pesos.bloco2):
        u, _, _ = layernorm_fwd(h @ blk.w1 + blk.b1, blk.ln1_g, blk.ln1_b)
        v, _, _ = layernorm_fwd(silu(u) @ blk.w2 + blk.b2, blk.ln2_g, blk.ln2_b)
        h = silu(h + v)
    deep = h @ pesos.w_head + pesos.b_head
    return (wide + deep).astype(np.float32), wn3_nan


def forward_mlp_raios_v2_numpy(X: np.ndarray, pesos: PesosMlpRaiosMultiHeadV2) -> np.ndarray:
    """Executa o forward calibrado de referência em NumPy garantindo `p15 <= p25` e `p10 <= p25`."""
    logits, wn3_nan = _forward_logits_v2_numpy(X, pesos)
    temps = np.where(wn3_nan, pesos.temp_sem_wn3[None, :], pesos.temp_com_wn3[None, :]).astype(np.float32)
    probs = np.clip(sigmoid_segura(logits / temps), 0.0, 1.0)
    p25 = probs[:, 0:1]
    p15 = np.minimum(probs[:, 1:2], p25)
    p10 = np.minimum(probs[:, 2:3], p25)
    return np.concatenate([p25, p15, p10], axis=1).astype(np.float32)


def _aplicar_model_dropout_raios(X_lote: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x_d = X_lote.copy()
    u = rng.random(len(x_d))
    x_d[np.ix_(u < 0.22, IDX_FONTES_RAIOS_V2["wn3"])] = np.nan
    m_ec = (u >= 0.22) & (u < 0.32)
    x_d[
        np.ix_(
            m_ec,
            IDX_FONTES_RAIOS_V2["ecmwf_ifs"]
            + IDX_FONTES_RAIOS_V2["ifs025"]
            + IDX_FONTES_RAIOS_V2["aifs_single"]
            + IDX_FONTES_RAIOS_V2["aifs_ens"]
            + IDX_FONTES_RAIOS_V2["ifs_ens"],
        )
    ] = np.nan
    m_ic = (u >= 0.32) & (u < 0.40)
    x_d[np.ix_(m_ic, IDX_FONTES_RAIOS_V2["icon"] + IDX_FONTES_RAIOS_V2["aicon"])] = np.nan
    m_sev = (u >= 0.40) & (u < 0.48)
    x_d[np.ix_(m_sev, IDX_FONTES_RAIOS_V2["wn3"] + IDX_FONTES_RAIOS_V2["icon"] + IDX_FONTES_RAIOS_V2["gfs"])] = np.nan
    return x_d


def treinar_mlp_raios_v2_numpy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    dim_oculta: int = 128,
    epocas: int = 12,
    tamanho_lote: int = 256,
    taxa_aprendizado: float = 2.5e-3,
    weight_decay: float = 3e-4,
    semente: int = 42,
) -> PesosMlpRaiosMultiHeadV2:
    """Treina a `MLP Wide & Deep Multi-Head ONNX v2` em NumPy com *Structured Model Dropout*."""
    rng = np.random.default_rng(semente)
    X_f = np.asarray(X_tr, dtype=np.float32)
    Y_tr = np.asarray(y_tr, dtype=np.float32)
    Y_va = np.asarray(y_val, dtype=np.float64)
    med, media, desvio = ajustar_preprocessamento(X_f, _LOG_MASK_V2)

    logits_anc_cape = np.zeros(len(IDX_CAPE_RAIOS_V2), dtype=np.float32)
    logits_anc_prec = np.zeros(len(IDX_PREC_RAIOS_V2), dtype=np.float32)
    d_in = 2 * len(COLUNAS_FEATURES_RAIOS_7D_V2) + 4
    h_dim = dim_oculta

    def _init_w(m: int, n: int) -> np.ndarray:
        return rng.normal(0.0, math.sqrt(2.0 / m), size=(m, n)).astype(np.float32)

    params: dict[str, np.ndarray] = {
        "w_wide": np.zeros((d_in, 3), dtype=np.float32),
        "b_wide": np.zeros(3, dtype=np.float32),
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
        "w_head": np.zeros((h_dim, 3), dtype=np.float32),
        "b_head": np.zeros(3, dtype=np.float32),
    }
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    passo = 0

    for _ in range(epocas):
        perm = rng.permutation(len(X_f))
        for ini in range(0, len(X_f), tamanho_lote):
            sl = perm[ini : ini + tamanho_lote]
            xb_raw = _aplicar_model_dropout_raios(X_f[sl], rng)
            h_all, _ = _montar_vetor_rede_numpy(xb_raw, med, media, desvio, logits_anc_cape, logits_anc_prec)
            yb = Y_tr[sl]
            nb = float(len(sl))

            z0 = h_all @ params["w_in"] + params["b_in"]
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

            logits = (h_all @ params["w_wide"] + params["b_wide"]) + (h_cur @ params["w_head"] + params["b_head"])
            dlogits = ((sigmoid_segura(logits) - yb) / (nb * 3.0)).astype(np.float32)

            grads: dict[str, np.ndarray] = {
                "w_wide": (h_all.T @ dlogits).astype(np.float32),
                "b_wide": dlogits.sum(axis=0).astype(np.float32),
                "w_head": (h_cur.T @ dlogits).astype(np.float32),
                "b_head": dlogits.sum(axis=0).astype(np.float32),
            }
            dh = (dlogits @ params["w_head"].T).astype(np.float32)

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

    bruto = PesosMlpRaiosMultiHeadV2(
        mediana=med,
        media=media,
        desvio=desvio,
        logits_anc_cape=logits_anc_cape,
        logits_anc_prec=logits_anc_prec,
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
        temp_com_wn3=np.ones(3, dtype=np.float32),
        temp_sem_wn3=np.ones(3, dtype=np.float32),
    )

    X_va_sem = np.asarray(X_val, dtype=np.float32).copy()
    X_va_sem[:, IDX_FONTES_RAIOS_V2["wn3"]] = np.nan
    logits_com, _ = _forward_logits_v2_numpy(X_val, bruto)
    logits_sem, _ = _forward_logits_v2_numpy(X_va_sem, bruto)
    t_com = np.array([ajustar_temperatura_logits(logits_com[:, j], Y_va[:, j]) for j in range(3)], dtype=np.float32)
    t_sem = np.array([ajustar_temperatura_logits(logits_sem[:, j], Y_va[:, j]) for j in range(3)], dtype=np.float32)

    return PesosMlpRaiosMultiHeadV2(
        mediana=bruto.mediana,
        media=bruto.media,
        desvio=bruto.desvio,
        logits_anc_cape=bruto.logits_anc_cape,
        logits_anc_prec=bruto.logits_anc_prec,
        w_wide=bruto.w_wide,
        b_wide=bruto.b_wide,
        w_in=bruto.w_in,
        b_in=bruto.b_in,
        ln_in_g=bruto.ln_in_g,
        ln_in_b=bruto.ln_in_b,
        bloco1=bruto.bloco1,
        bloco2=bruto.bloco2,
        w_head=bruto.w_head,
        b_head=bruto.b_head,
        temp_com_wn3=t_com,
        temp_sem_wn3=t_sem,
    )


def exportar_mlp_raios_v2_para_onnx(pesos: PesosMlpRaiosMultiHeadV2, destino_onnx: Path) -> Path:
    """Exporta `mlp_raios_multihead_7d_v2.onnx` (`opset 17`, `ir_version = 9`) sem `PyTorch`."""
    c = ConstrutorGrafoOnnx()
    h_prep, is_nan = c.adicionar_preprocessamento_isnan(
        "features", pesos.mediana, pesos.media, pesos.desvio, _LOG_MASK_V2
    )
    anc_c, nv_c = c.adicionar_ancora_dinamica(
        "features", IDX_CAPE_RAIOS_V2, pesos.logits_anc_cape, fallback_escalar=0.0, aplicar_log1p=True, prefixo="anc_c"
    )
    anc_p, nv_p = c.adicionar_ancora_dinamica(
        "features", IDX_PREC_RAIOS_V2, pesos.logits_anc_prec, fallback_escalar=0.0, aplicar_log1p=True, prefixo="anc_p"
    )
    c.nos.append(helper.make_node("Concat", [h_prep, anc_c, nv_c, anc_p, nv_p], ["h_all"], axis=1))

    ww = c.adicionar_constante("wide_w", np.asarray(pesos.w_wide, dtype=np.float32))
    bw = c.adicionar_constante("wide_b", np.asarray(pesos.b_wide, dtype=np.float32))
    c.nos.append(helper.make_node("MatMul", ["h_all", ww], ["wide_mm"]))
    c.nos.append(helper.make_node("Add", ["wide_mm", bw], ["wide_out"]))

    h_cur = c.adicionar_silu(
        c.adicionar_linear_layernorm("h_all", pesos.w_in, pesos.b_in, pesos.ln_in_g, pesos.ln_in_b, "in"), "in"
    )
    h_cur = c.adicionar_bloco_residual(h_cur, pesos.bloco1, "b1")
    h_cur = c.adicionar_bloco_residual(h_cur, pesos.bloco2, "b2")
    wh = c.adicionar_constante("head_w", np.asarray(pesos.w_head, dtype=np.float32))
    bh = c.adicionar_constante("head_b", np.asarray(pesos.b_head, dtype=np.float32))
    c.nos.append(helper.make_node("MatMul", [h_cur, wh], ["deep_mm"]))
    c.nos.append(helper.make_node("Add", ["deep_mm", bh], ["deep_out"]))
    c.nos.append(helper.make_node("Add", ["wide_out", "deep_out"], ["logits"]))

    c_ax1 = c.adicionar_constante("ax1", np.array([1], dtype=np.int64))
    c_s0 = c.adicionar_constante("s0", np.array([0], dtype=np.int64))
    c_s1 = c.adicionar_constante("s1", np.array([1], dtype=np.int64))
    c_s2 = c.adicionar_constante("s2", np.array([2], dtype=np.int64))
    c_s3 = c.adicionar_constante("s3", np.array([3], dtype=np.int64))
    c_zero = c.adicionar_constante("c_zero", np.array(0.0, dtype=np.float32))
    c_um = c.adicionar_constante("c_um", np.array(1.0, dtype=np.float32))

    c.nos.append(helper.make_node("Slice", [is_nan, c_s0, c_s1, c_ax1], ["wn3_is_nan"]))
    ct_com = c.adicionar_constante("temp_com_wn3", np.asarray(pesos.temp_com_wn3, dtype=np.float32))
    ct_sem = c.adicionar_constante("temp_sem_wn3", np.asarray(pesos.temp_sem_wn3, dtype=np.float32))
    c.nos.append(helper.make_node("Where", ["wn3_is_nan", ct_sem, ct_com], ["temp_eff"]))
    c.nos.append(helper.make_node("Div", ["logits", "temp_eff"], ["logits_cal"]))
    c.nos.append(helper.make_node("Sigmoid", ["logits_cal"], ["probs_raw"]))
    c.nos.append(helper.make_node("Clip", ["probs_raw", c_zero, c_um], ["probs_clip"]))

    # Invariantes estruturais de inclusão de conjuntos: p15 <= p25 e p10 <= p25
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s0, c_s1, c_ax1], ["p25"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s1, c_s2, c_ax1], ["p15_raw"]))
    c.nos.append(helper.make_node("Slice", ["probs_clip", c_s2, c_s3, c_ax1], ["p10_raw"]))
    c.nos.append(helper.make_node("Min", ["p15_raw", "p25"], ["p15"]))
    c.nos.append(helper.make_node("Min", ["p10_raw", "p25"], ["p10"]))
    c.nos.append(helper.make_node("Concat", ["p25", "p15", "p10"], ["probs_3alvos"], axis=1))

    return c.finalizar_e_salvar(
        "mlp_raios_multihead_7d_v2",
        helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", len(COLUNAS_FEATURES_RAIOS_7D_V2)]),
        helper.make_tensor_value_info("probs_3alvos", TensorProto.FLOAT, ["batch", 3]),
        destino_onnx,
    )


def prever_raios_operacional_onnx(
    df: pl.DataFrame,
    caminho_onnx: Path,
    *,
    dsn_sentry: str | None = None,
) -> pl.DataFrame:
    """Executa inferência CPU da `MLP Raios v2 ONNX`, reportando ao Sentry se `WeatherNext 3` faltar."""
    X = extrair_matriz_features_raios_v2(df)
    wn3_nan = np.isnan(X[:, 0])
    if bool(wn3_nan.any()):
        relatar_erro_sentry(
            dsn=dsn_sentry,
            servico="aresta_pipelines",
            contexto="previsao_raios_v2_wn3_ausente",
            erro=RuntimeWarning(
                f"WeatherNext 3 ausente em {int(wn3_nan.sum())}/{len(X)} linhas de raios v2; "
                "calibração condicional e âncoras dinâmicas adaptadas no ONNX."
            ),
            nivel="warning",
        )
    probs = inferir_sessao_onnx_cpu(caminho_onnx, X)
    modos = np.where(wn3_nan, "mlp_onnx_v2_sem_wn3", "mlp_onnx_v2_completo")
    return df.with_columns(
        pl.Series("prob_raio_25km_n2", probs[:, 0].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_raio_15km_n2", probs[:, 1].astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_tempestade_forte_25km_n10", probs[:, 2].astype(np.float64), dtype=pl.Float64),
        pl.Series("modo_previsao", modos),
    )
