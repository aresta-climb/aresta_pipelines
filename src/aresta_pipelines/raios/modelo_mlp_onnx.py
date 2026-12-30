# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""MLP Residual Multi-Head ONNX (opset 17) com máscara explícita de `NaN` e Temperature Scaling.

Prevê simultaneamente os 3 alvos de segurança elétrica para escalada em um único grafo ONNX
compacto (~`378 KB` com `106` features e `dim_oculta = 128`), sem nenhuma dependência de `PyTorch`
no runtime de inferência:
- Cabeça 0: `P(raio <= 25 km, N >= 2)` — risco regional (selo principal UX);
- Cabeça 1: `P(raio <= 15 km, N >= 2)` — risco direto sobre o pico/paredão;
- Cabeça 2: `P(raio <= 25 km, N >= 10)` — tempestade elétrica forte.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from scipy.optimize import minimize_scalar

_EPS_LN = np.float32(1e-5)


@dataclass(frozen=True)
class BlocoResidualPesos:
    """Matrizes de pesos de um bloco residual (`Linear + LayerNorm + SiLU` × 2 + atalho)."""

    w1: np.ndarray  # (H, H)
    b1: np.ndarray  # (H,)
    ln1_g: np.ndarray  # (H,)
    ln1_b: np.ndarray  # (H,)
    w2: np.ndarray  # (H, H)
    b2: np.ndarray  # (H,)
    ln2_g: np.ndarray  # (H,)
    ln2_b: np.ndarray  # (H,)


@dataclass(frozen=True)
class PesosMlpRaiosMultiHead:
    """Estado completo e independente de framework da MLP Residual Multi-Head calibrada."""

    log_mask: np.ndarray  # (D,)
    mediana: np.ndarray  # (D,)
    media: np.ndarray  # (D,)
    desvio: np.ndarray  # (D,)
    w_in: np.ndarray  # (2*D, H)
    b_in: np.ndarray  # (H,)
    ln_in_g: np.ndarray  # (H,)
    ln_in_b: np.ndarray  # (H,)
    bloco1: BlocoResidualPesos
    bloco2: BlocoResidualPesos
    w_head: np.ndarray  # (H, 3)
    b_head: np.ndarray  # (3,)
    temperaturas: np.ndarray  # (3,) > 0


def ajustar_preprocessamento(
    X_treino: np.ndarray,
    log_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula `(mediana, media, desvio)` exclusivamente no treino sem warnings em colunas `NaN`."""
    X_f = np.asarray(X_treino, dtype=np.float32)
    mask = np.asarray(log_mask, dtype=np.float32)
    n_cols = X_f.shape[1]
    med = np.zeros(n_cols, dtype=np.float32)
    for j in range(n_cols):
        col = X_f[:, j]
        valid = col[np.isfinite(col)]
        if len(valid):
            med[j] = np.float32(np.median(valid))
    X_c = np.where(np.isnan(X_f), med, X_f)
    X_t = np.where(mask > 0.5, np.log1p(np.clip(X_c, 0.0, None)), X_c)
    media = X_t.mean(axis=0).astype(np.float32)
    desvio = X_t.std(axis=0).astype(np.float32)
    desvio = np.where(desvio < 1e-5, 1.0, desvio).astype(np.float32)
    return med, media, desvio


def _sigmoid_segura(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-z_c))).astype(np.float32)


def _silu(z: np.ndarray) -> np.ndarray:
    return (z * _sigmoid_segura(z)).astype(np.float32)


def _silu_deriv(z: np.ndarray) -> np.ndarray:
    s = _sigmoid_segura(z)
    return (s * (1.0 + z * (1.0 - s))).astype(np.float32)


def _layernorm_fwd(
    z: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = z.mean(axis=-1, keepdims=True)
    var = ((z - mu) ** 2).mean(axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(var + _EPS_LN)).astype(np.float32)
    xh = ((z - mu) * inv).astype(np.float32)
    return (xh * g + b).astype(np.float32), xh, inv


def _layernorm_bwd(
    dy: np.ndarray,
    xh: np.ndarray,
    inv: np.ndarray,
    g: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dg = (dy * xh).sum(axis=0).astype(np.float32)
    db = dy.sum(axis=0).astype(np.float32)
    dxh = dy * g
    dz = inv * (
        dxh - dxh.mean(axis=-1, keepdims=True) - xh * (dxh * xh).mean(axis=-1, keepdims=True)
    )
    return dz.astype(np.float32), dg, db


def _preparar_entrada_concat(
    X: np.ndarray,
    log_mask: np.ndarray,
    mediana: np.ndarray,
    media: np.ndarray,
    desvio: np.ndarray,
) -> np.ndarray:
    X_f = np.asarray(X, dtype=np.float32)
    is_nan = np.isnan(X_f)
    X_c = np.where(is_nan, mediana, X_f)
    X_log = np.log1p(np.clip(X_c, 0.0, None))
    X_t = np.where(log_mask > 0.5, X_log, X_c)
    X_norm = np.clip((X_t - media) / desvio, -10.0, 10.0).astype(np.float32)
    return np.concatenate([X_norm, is_nan.astype(np.float32)], axis=1)


def ajustar_temperatura_logits(logits: np.ndarray, y_bin: np.ndarray) -> float:
    """Ajusta o escalar `T > 0` de *Temperature Scaling* minimizando a log-loss de validação."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.float64)

    def _perda(t: float) -> float:
        zc = np.clip(z / t, -40.0, 40.0)
        # log(1 + exp(zc)) - y * zc = BCE numericamente estável
        return float(np.mean(np.logaddexp(0.0, zc) - y * zc))

    res = minimize_scalar(_perda, bounds=(0.15, 10.0), method="bounded")
    return float(res.x)


def forward_mlp_numpy(
    X: np.ndarray,
    pesos: PesosMlpRaiosMultiHead,
) -> tuple[np.ndarray, np.ndarray]:
    """Executa o forward de referência em NumPy puro retornando `(logits_brutos, probs_calibradas)`."""
    h_in = _preparar_entrada_concat(X, pesos.log_mask, pesos.mediana, pesos.media, pesos.desvio)
    h, _, _ = _layernorm_fwd(h_in @ pesos.w_in + pesos.b_in, pesos.ln_in_g, pesos.ln_in_b)
    h = _silu(h)

    for blk in (pesos.bloco1, pesos.bloco2):
        u, _, _ = _layernorm_fwd(h @ blk.w1 + blk.b1, blk.ln1_g, blk.ln1_b)
        u = _silu(u)
        v, _, _ = _layernorm_fwd(u @ blk.w2 + blk.b2, blk.ln2_g, blk.ln2_b)
        h = _silu(h + v)

    logits = (h @ pesos.w_head + pesos.b_head).astype(np.float32)
    probs = _sigmoid_segura(logits / pesos.temperaturas.astype(np.float32))
    return logits, probs


def treinar_mlp_multihead_numpy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    log_mask: np.ndarray,
    *,
    dim_oculta: int = 128,
    epocas: int = 12,
    tamanho_lote: int = 256,
    taxa_aprendizado: float = 2.5e-3,
    weight_decay: float = 3e-4,
    semente: int = 42,
) -> PesosMlpRaiosMultiHead:
    """Treina a `MLP Residual Multi-Head` em NumPy puro (AdamW + Temperature Scaling na validação)."""
    rng = np.random.default_rng(semente)
    med, media, desvio = ajustar_preprocessamento(X_tr, log_mask)
    H_tr = _preparar_entrada_concat(X_tr, log_mask, med, media, desvio)
    H_va = _preparar_entrada_concat(X_val, log_mask, med, media, desvio)
    Y_tr = np.asarray(y_tr, dtype=np.float32)
    Y_va = np.asarray(y_val, dtype=np.float32)

    d_in = H_tr.shape[1]
    h_dim = dim_oculta

    def _init_w(m: int, n: int) -> np.ndarray:
        lim = np.sqrt(2.0 / m)
        return rng.normal(0.0, lim, size=(m, n)).astype(np.float32)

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
        "w_head": _init_w(h_dim, 3),
        "b_head": np.zeros(3, dtype=np.float32),
    }

    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    passo = 0
    n_tr = H_tr.shape[0]

    for _ in range(epocas):
        perm = rng.permutation(n_tr)
        for ini in range(0, n_tr, tamanho_lote):
            sl = perm[ini : ini + tamanho_lote]
            xb, yb = H_tr[sl], Y_tr[sl]
            nb = float(xb.shape[0])

            # Forward com cache de ativações
            z0 = xb @ params["w_in"] + params["b_in"]
            ln0, xh0, inv0 = _layernorm_fwd(z0, params["ln_in_g"], params["ln_in_b"])
            h0 = _silu(ln0)

            caches_blk = []
            h_cur = h0
            for pf in ("b1", "b2"):
                z1 = h_cur @ params[f"{pf}_w1"] + params[f"{pf}_b1"]
                ln1, xh1, inv1 = _layernorm_fwd(z1, params[f"{pf}_ln1_g"], params[f"{pf}_ln1_b"])
                u1 = _silu(ln1)
                z2 = u1 @ params[f"{pf}_w2"] + params[f"{pf}_b2"]
                ln2, xh2, inv2 = _layernorm_fwd(z2, params[f"{pf}_ln2_g"], params[f"{pf}_ln2_b"])
                soma = h_cur + ln2
                h_prox = _silu(soma)
                caches_blk.append((pf, h_cur, ln1, xh1, inv1, u1, xh2, inv2, soma))
                h_cur = h_prox

            logits = h_cur @ params["w_head"] + params["b_head"]
            probs = _sigmoid_segura(logits)
            dlogits = ((probs - yb) / (nb * 3.0)).astype(np.float32)

            grads: dict[str, np.ndarray] = {
                "w_head": (h_cur.T @ dlogits).astype(np.float32),
                "b_head": dlogits.sum(axis=0).astype(np.float32),
            }
            dh = (dlogits @ params["w_head"].T).astype(np.float32)

            for pf, h_in_b, ln1, xh1, inv1, u1, xh2, inv2, soma in reversed(caches_blk):
                dsoma = dh * _silu_deriv(soma)
                dz2, dg2, db2 = _layernorm_bwd(dsoma, xh2, inv2, params[f"{pf}_ln2_g"])
                grads[f"{pf}_ln2_g"] = dg2
                grads[f"{pf}_ln2_b"] = db2
                grads[f"{pf}_w2"] = (u1.T @ dz2).astype(np.float32)
                grads[f"{pf}_b2"] = dz2.sum(axis=0).astype(np.float32)
                du1 = dz2 @ params[f"{pf}_w2"].T
                dln1 = du1 * _silu_deriv(ln1)
                dz1, dg1, db1 = _layernorm_bwd(dln1, xh1, inv1, params[f"{pf}_ln1_g"])
                grads[f"{pf}_ln1_g"] = dg1
                grads[f"{pf}_ln1_b"] = db1
                grads[f"{pf}_w1"] = (h_in_b.T @ dz1).astype(np.float32)
                grads[f"{pf}_b1"] = dz1.sum(axis=0).astype(np.float32)
                dh = (dsoma + dz1 @ params[f"{pf}_w1"].T).astype(np.float32)

            dln0 = dh * _silu_deriv(ln0)
            dz0, dg0, db0 = _layernorm_bwd(dln0, xh0, inv0, params["ln_in_g"])
            grads["ln_in_g"] = dg0
            grads["ln_in_b"] = db0
            grads["w_in"] = (xb.T @ dz0).astype(np.float32)
            grads["b_in"] = dz0.sum(axis=0).astype(np.float32)

            # Atualização AdamW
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

    pesos_brutos = PesosMlpRaiosMultiHead(
        log_mask=np.asarray(log_mask, dtype=np.float32),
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
        temperaturas=np.ones(3, dtype=np.float32),
    )

    # Ajusta Temperature Scaling por cabeça na validação (zero vazamento)
    h_va_in = H_va
    ln0_v, _, _ = _layernorm_fwd(h_va_in @ pesos_brutos.w_in + pesos_brutos.b_in, pesos_brutos.ln_in_g, pesos_brutos.ln_in_b)
    hv = _silu(ln0_v)
    for blk in (pesos_brutos.bloco1, pesos_brutos.bloco2):
        uv, _, _ = _layernorm_fwd(hv @ blk.w1 + blk.b1, blk.ln1_g, blk.ln1_b)
        vv, _, _ = _layernorm_fwd(_silu(uv) @ blk.w2 + blk.b2, blk.ln2_g, blk.ln2_b)
        hv = _silu(hv + vv)
    logits_va = hv @ pesos_brutos.w_head + pesos_brutos.b_head
    temps = np.array([ajustar_temperatura_logits(logits_va[:, j], Y_va[:, j]) for j in range(3)], dtype=np.float32)

    return PesosMlpRaiosMultiHead(
        log_mask=pesos_brutos.log_mask,
        mediana=pesos_brutos.mediana,
        media=pesos_brutos.media,
        desvio=pesos_brutos.desvio,
        w_in=pesos_brutos.w_in,
        b_in=pesos_brutos.b_in,
        ln_in_g=pesos_brutos.ln_in_g,
        ln_in_b=pesos_brutos.ln_in_b,
        bloco1=pesos_brutos.bloco1,
        bloco2=pesos_brutos.bloco2,
        w_head=pesos_brutos.w_head,
        b_head=pesos_brutos.b_head,
        temperaturas=temps,
    )


def exportar_mlp_raios_para_onnx(
    pesos: PesosMlpRaiosMultiHead,
    caminho_onnx: Path,
) -> Path:
    """Constrói e salva o grafo ONNX opset 17 completo (sem `PyTorch`), validando com `onnx.checker`."""
    d_in = int(pesos.log_mask.shape[0])
    inits: list[onnx.TensorProto] = []
    nos: list[onnx.NodeProto] = []

    def _add_init(nome: str, arr: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(np.asarray(arr), name=nome))
        return nome

    def _add_silu(entrada: str, prefixo: str) -> str:
        sig = f"{prefixo}_sig"
        out = f"{prefixo}_silu"
        nos.append(helper.make_node("Sigmoid", [entrada], [sig]))
        nos.append(helper.make_node("Mul", [entrada, sig], [out]))
        return out

    def _add_linear_ln(
        entrada: str,
        w: np.ndarray,
        b: np.ndarray,
        g: np.ndarray,
        beta: np.ndarray,
        prefixo: str,
    ) -> str:
        wn = _add_init(f"{prefixo}_w", w.astype(np.float32))
        bn = _add_init(f"{prefixo}_b", b.astype(np.float32))
        gn = _add_init(f"{prefixo}_g", g.astype(np.float32))
        betan = _add_init(f"{prefixo}_beta", beta.astype(np.float32))
        mm = f"{prefixo}_mm"
        lin = f"{prefixo}_lin"
        ln_out = f"{prefixo}_ln"
        nos.append(helper.make_node("MatMul", [entrada, wn], [mm]))
        nos.append(helper.make_node("Add", [mm, bn], [lin]))
        nos.append(helper.make_node("LayerNormalization", [lin, gn, betan], [ln_out], axis=-1, epsilon=float(_EPS_LN)))
        return ln_out

    # 1. Pré-processamento + máscara explícita de NaN embutidos no grafo
    c_med = _add_init("c_mediana", pesos.mediana.astype(np.float32))
    c_media = _add_init("c_media", pesos.media.astype(np.float32))
    c_desvio = _add_init("c_desvio", pesos.desvio.astype(np.float32))
    c_log_bool = _add_init("c_log_bool", (pesos.log_mask > 0.5).astype(np.bool_))
    c_zero = _add_init("c_zero", np.array(0.0, dtype=np.float32))
    c_um = _add_init("c_um", np.array(1.0, dtype=np.float32))
    c_m10 = _add_init("c_m10", np.array(-10.0, dtype=np.float32))
    c_p10 = _add_init("c_p10", np.array(10.0, dtype=np.float32))

    nos.append(helper.make_node("IsNaN", ["features"], ["is_nan"]))
    nos.append(helper.make_node("Where", ["is_nan", c_med, "features"], ["x_clean"]))
    nos.append(helper.make_node("Clip", ["x_clean", c_zero], ["x_pos"]))
    nos.append(helper.make_node("Add", ["x_pos", c_um], ["x_pos1"]))
    nos.append(helper.make_node("Log", ["x_pos1"], ["x_log"]))
    nos.append(helper.make_node("Where", [c_log_bool, "x_log", "x_clean"], ["x_t"]))
    nos.append(helper.make_node("Sub", ["x_t", c_media], ["x_cent"]))
    nos.append(helper.make_node("Div", ["x_cent", c_desvio], ["x_pad"]))
    nos.append(helper.make_node("Clip", ["x_pad", c_m10, c_p10], ["x_norm"]))
    nos.append(helper.make_node("Cast", ["is_nan"], ["is_nan_f"], to=TensorProto.FLOAT))
    nos.append(helper.make_node("Concat", ["x_norm", "is_nan_f"], ["h_in"], axis=1))

    # 2. Projeção inicial + 2 Blocos Residuais
    h_cur = _add_silu(_add_linear_ln("h_in", pesos.w_in, pesos.b_in, pesos.ln_in_g, pesos.ln_in_b, "in"), "in")
    for idx_b, blk in enumerate((pesos.bloco1, pesos.bloco2), start=1):
        u = _add_silu(_add_linear_ln(h_cur, blk.w1, blk.b1, blk.ln1_g, blk.ln1_b, f"b{idx_b}_1"), f"b{idx_b}_1")
        v = _add_linear_ln(u, blk.w2, blk.b2, blk.ln2_g, blk.ln2_b, f"b{idx_b}_2")
        soma = f"b{idx_b}_soma"
        nos.append(helper.make_node("Add", [h_cur, v], [soma]))
        h_cur = _add_silu(soma, f"b{idx_b}_out")

    # 3. Cabeça Multi-Head + Temperature Scaling + Sigmoid
    wh = _add_init("head_w", pesos.w_head.astype(np.float32))
    bh = _add_init("head_b", pesos.b_head.astype(np.float32))
    ct = _add_init("temperaturas", pesos.temperaturas.astype(np.float32))
    nos.append(helper.make_node("MatMul", [h_cur, wh], ["head_mm"]))
    nos.append(helper.make_node("Add", ["head_mm", bh], ["logits"]))
    nos.append(helper.make_node("Div", ["logits", ct], ["logits_cal"]))
    nos.append(helper.make_node("Sigmoid", ["logits_cal"], ["probs_3alvos"]))

    grafo = helper.make_graph(
        nos,
        "mlp_raios_multihead_7d_v1",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", d_in])],
        [helper.make_tensor_value_info("probs_3alvos", TensorProto.FLOAT, ["batch", 3])],
        initializer=inits,
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo.ir_version = 9
    onnx.checker.check_model(modelo)
    caminho_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(modelo, str(caminho_onnx))
    return caminho_onnx


def inferir_mlp_raios_onnx(
    caminho_onnx: Path,
    X: np.ndarray,
    *,
    tamanho_lote: int = 512,
) -> np.ndarray:
    """Executa inferência CPU via `onnxruntime` em mini-lotes mantendo pico de RAM ~`62 MB`."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Entrada deve ser matriz 2D (N, n_features); recebido ndim={arr.ndim}.")
    if arr.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)

    opcoes = ort.SessionOptions()
    opcoes.intra_op_num_threads = 1
    opcoes.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(caminho_onnx), sess_options=opcoes, providers=["CPUExecutionProvider"])
    nome_in = sess.get_inputs()[0].name

    saidas: list[np.ndarray] = []
    for ini in range(0, arr.shape[0], tamanho_lote):
        bloco = np.ascontiguousarray(arr[ini : ini + tamanho_lote])
        saidas.append(np.asarray(sess.run(None, {nome_in: bloco})[0], dtype=np.float32))
    return np.concatenate(saidas, axis=0)
