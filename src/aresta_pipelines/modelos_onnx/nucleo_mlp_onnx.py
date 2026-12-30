# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Núcleo compartilhado da família `MLP Multi-Head ONNX` (`opset 17`, zero `PyTorch` em produção).

Centraliza os blocos determinísticos reutilizados em toda a suíte meteorológica do Aresta Climb
(Golden Set Observacional v2, Consenso de Secagem 7d, Consenso de Chuva 7d e Previsão de Raios 7d):
- Construção de grafos ONNX opset 17 (`ir_version = 9`) com máscara `IsNaN` explícita,
  âncoras dinâmicas ponderadas por precisão re-normalizadas sobre fontes vivas e blocos residuais;
- Referência numérica exata em `NumPy` puro (`LayerNorm`, `SiLU`, `Softplus`, calibração de
  temperatura e fator de Jensen);
- Inferência CPU determinística em `onnxruntime` (1 thread, mini-lotes) e auditoria fail-fast;
- Particionamento **5-Fold Espaço-Temporal Estrito com embargo (`±2 dias`)**.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold

EPS_LAYERNORM = np.float32(1e-5)
_EPS_PESO = np.float32(1e-8)


@dataclass(frozen=True)
class BlocoResidualPesos:
    """Matrizes de pesos de um bloco residual (`Linear + LayerNorm + SiLU` × 2 + conexão de atalho)."""

    w1: np.ndarray  # (H, H)
    b1: np.ndarray  # (H,)
    ln1_g: np.ndarray  # (H,)
    ln1_b: np.ndarray  # (H,)
    w2: np.ndarray  # (H, H)
    b2: np.ndarray  # (H,)
    ln2_g: np.ndarray  # (H,)
    ln2_b: np.ndarray  # (H,)


@dataclass(frozen=True)
class ResultadoAuditoriaOnnx:
    """Resumo auditável da validação independente de um artefato `.onnx` em CPU."""

    tamanho_bytes: int
    contem_isnan: bool
    erro_max_paridade: float
    latencia_ms_p50: float
    total_nao_finitos: int


def sigmoid_segura(z: np.ndarray) -> np.ndarray:
    """Aplica sigmoide protegida contra overflow em `float32`."""
    z_c = np.clip(np.asarray(z, dtype=np.float32), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-z_c))).astype(np.float32)


def silu(z: np.ndarray) -> np.ndarray:
    """Ativação `SiLU` (`z * sigmoid(z)`) em `float32`."""
    z_f = np.asarray(z, dtype=np.float32)
    return (z_f * sigmoid_segura(z_f)).astype(np.float32)


def silu_deriv(z: np.ndarray) -> np.ndarray:
    """Derivada analítica de `SiLU` em `float32`."""
    z_f = np.asarray(z, dtype=np.float32)
    s = sigmoid_segura(z_f)
    return (s * (1.0 + z_f * (1.0 - s))).astype(np.float32)


def softplus_segura(z: np.ndarray) -> np.ndarray:
    """`log(1 + exp(z))` numericamente estável em `float32`."""
    z_f = np.asarray(z, dtype=np.float32)
    return (np.maximum(z_f, 0.0) + np.log1p(np.exp(-np.abs(z_f)))).astype(np.float32)


def layernorm_fwd(
    z: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Executa `LayerNormalization` ao longo do último eixo retornando `(saida, x_norm, inv_std)`."""
    z_f = np.asarray(z, dtype=np.float32)
    mu = z_f.mean(axis=-1, keepdims=True)
    var = ((z_f - mu) ** 2).mean(axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(var + EPS_LAYERNORM)).astype(np.float32)
    xh = ((z_f - mu) * inv).astype(np.float32)
    return (xh * g + b).astype(np.float32), xh, inv


def layernorm_bwd(
    dy: np.ndarray,
    xh: np.ndarray,
    inv: np.ndarray,
    g: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula gradientes analíticos `(dz, dg, db)` da `LayerNormalization`."""
    dg = (dy * xh).sum(axis=0).astype(np.float32)
    db = dy.sum(axis=0).astype(np.float32)
    dxh = dy * g
    dz = inv * (
        dxh - dxh.mean(axis=-1, keepdims=True) - xh * (dxh * xh).mean(axis=-1, keepdims=True)
    )
    return dz.astype(np.float32), dg, db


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
        if len(valid) > 0:
            med[j] = np.float32(np.median(valid))
    X_c = np.where(np.isnan(X_f), med, X_f)
    X_t = np.where(mask > 0.5, np.log1p(np.clip(X_c, 0.0, None)), X_c)
    media = X_t.mean(axis=0).astype(np.float32)
    desvio = X_t.std(axis=0).astype(np.float32)
    desvio = np.where(desvio < 1e-5, 1.0, desvio).astype(np.float32)
    return med, media, desvio


def preparar_entrada_isnan_numpy(
    X: np.ndarray,
    mediana: np.ndarray,
    media: np.ndarray,
    desvio: np.ndarray,
    log_mask: np.ndarray,
    *,
    limite_z: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Imputa `NaN`, aplica `log1p`/`z-score` limitado e concatena máscara explícita `IsNaN`."""
    X_f = np.asarray(X, dtype=np.float32)
    is_nan = np.isnan(X_f)
    X_c = np.where(is_nan, mediana, X_f)
    X_log = np.log1p(np.clip(X_c, 0.0, None))
    X_t = np.where(log_mask > 0.5, X_log, X_c)
    X_norm = np.clip((X_t - media) / desvio, -limite_z, limite_z).astype(np.float32)
    concat = np.concatenate([X_norm, is_nan.astype(np.float32)], axis=1)
    return concat, is_nan


def calcular_ancora_dinamica_numpy(
    X: np.ndarray,
    indices_colunas: tuple[int, ...],
    logits_pesos: np.ndarray,
    *,
    fallback_escalar: float,
    aplicar_log1p: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula âncora ponderada por precisão re-normalizada sobre os canais não-`NaN` (NumPy)."""
    sub = np.asarray(X[:, list(indices_colunas)], dtype=np.float32)
    valido = ~np.isnan(sub)
    v_f = valido.astype(np.float32)
    sub_z = np.where(valido, sub, np.float32(0.0))
    sub_t = np.log1p(np.clip(sub_z, 0.0, None)) if aplicar_log1p else sub_z

    logits = np.asarray(logits_pesos, dtype=np.float32)
    w_base = np.exp(logits - np.max(logits)).astype(np.float32)[None, :]
    w_eff = w_base * v_f
    soma_w = w_eff.sum(axis=1)
    n_vivos = v_f.sum(axis=1).astype(np.float32)
    media = (sub_t * w_eff).sum(axis=1) / np.maximum(soma_w, _EPS_PESO)
    ancora = np.where(soma_w > _EPS_PESO, media, np.float32(fallback_escalar)).astype(np.float32)
    return ancora, n_vivos


def ajustar_temperatura_logits(logits: np.ndarray, y_bin: np.ndarray) -> float:
    """Ajusta o escalar `T > 0` de *Temperature Scaling* minimizando a log-loss de validação."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.float64)

    def _perda(t: float) -> float:
        zc = np.clip(z / t, -40.0, 40.0)
        return float(np.mean(np.logaddexp(0.0, zc) - y * zc))

    res = minimize_scalar(_perda, bounds=(0.15, 10.0), method="bounded")
    return float(res.x)


def ajustar_fator_jensen(chuva_bruta: np.ndarray, y_obs: np.ndarray) -> float:
    """Calcula a razão de correção de Jensen/Duan preservando volume médio sem viés."""
    soma_bruta = float(np.sum(np.clip(np.asarray(chuva_bruta, dtype=np.float64), 0.0, None)))
    if soma_bruta <= 0.0:
        return 1.0
    return float(np.sum(np.asarray(y_obs, dtype=np.float64)) / soma_bruta)


def gerar_splits_espaco_temporais(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    instantes_s: np.ndarray,
    *,
    n_folds: int = 5,
    embargo_dias: int = 2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Gera `n_folds` pares disjuntos `(treino, validacao)` em espaço (`0,5°`) e tempo (`±embargo_dias`).

    Cada fold `k` avalia exclusivamente o cruzamento `(S_k, T_k)` e exclui do treino tanto o bloco
    espacial `S_k` quanto toda observação dentro do intervalo `[t_min(T_k) - embargo, t_max(T_k) + embargo]`.
    """
    lats = np.asarray(latitudes, dtype=np.float64)
    lons = np.asarray(longitudes, dtype=np.float64)
    ts = np.asarray(instantes_s, dtype=np.float64)

    blocos_esp = np.floor(lats / 0.5).astype(np.int64) * 100_000 + np.floor(lons / 0.5).astype(np.int64)
    s_folds = np.empty(len(lats), dtype=np.int32)
    gkf = GroupKFold(n_splits=n_folds)
    for k, (_, idx_va) in enumerate(gkf.split(np.zeros(len(lats)), groups=blocos_esp)):
        s_folds[idx_va] = k

    ts_unicos = np.unique(ts)
    bordas = np.linspace(0, len(ts_unicos), n_folds + 1, dtype=np.int64)
    t_folds = np.zeros(len(ts), dtype=np.int32)
    for k in range(n_folds):
        t_ini = ts_unicos[bordas[k]]
        t_fim = ts_unicos[bordas[k + 1] - 1]
        t_folds[(ts >= t_ini) & (ts <= t_fim)] = k

    embargo_s = float(embargo_dias) * 86_400.0
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        m_va = (s_folds == k) & (t_folds == k)
        t_min_k = float(ts[t_folds == k].min())
        t_max_k = float(ts[t_folds == k].max())
        fora_embargo = (ts < (t_min_k - embargo_s)) | (ts > (t_max_k + embargo_s))
        m_tr = (s_folds != k) & fora_embargo
        splits.append((m_tr, m_va))
    return splits


class ConstrutorGrafoOnnx:
    """Construtor declarativo de grafos ONNX opset 17 (`ir_version = 9`) independente de `PyTorch`."""

    def __init__(self) -> None:
        self.inits: list[onnx.TensorProto] = []
        self.nos: list[onnx.NodeProto] = []

    def adicionar_constante(self, nome: str, arr: np.ndarray) -> str:
        """Registra um inicializador constante no grafo e retorna seu nome simbólico."""
        self.inits.append(numpy_helper.from_array(np.asarray(arr), name=nome))
        return nome

    def adicionar_silu(self, entrada: str, prefixo: str) -> str:
        """Adiciona `SiLU(x) = x * Sigmoid(x)` ao grafo."""
        sig = f"{prefixo}_sig"
        out = f"{prefixo}_silu"
        self.nos.append(helper.make_node("Sigmoid", [entrada], [sig]))
        self.nos.append(helper.make_node("Mul", [entrada, sig], [out]))
        return out

    def adicionar_linear_layernorm(
        self,
        entrada: str,
        w: np.ndarray,
        b: np.ndarray,
        g: np.ndarray,
        beta: np.ndarray,
        prefixo: str,
    ) -> str:
        """Adiciona `MatMul + Add + LayerNormalization` ao grafo."""
        wn = self.adicionar_constante(f"{prefixo}_w", np.asarray(w, dtype=np.float32))
        bn = self.adicionar_constante(f"{prefixo}_b", np.asarray(b, dtype=np.float32))
        gn = self.adicionar_constante(f"{prefixo}_g", np.asarray(g, dtype=np.float32))
        betan = self.adicionar_constante(f"{prefixo}_beta", np.asarray(beta, dtype=np.float32))
        mm = f"{prefixo}_mm"
        lin = f"{prefixo}_lin"
        ln_out = f"{prefixo}_ln"
        self.nos.append(helper.make_node("MatMul", [entrada, wn], [mm]))
        self.nos.append(helper.make_node("Add", [mm, bn], [lin]))
        self.nos.append(
            helper.make_node("LayerNormalization", [lin, gn, betan], [ln_out], axis=-1, epsilon=float(EPS_LAYERNORM))
        )
        return ln_out

    def adicionar_bloco_residual(
        self,
        entrada: str,
        bloco: BlocoResidualPesos,
        prefixo: str,
    ) -> str:
        """Adiciona bloco residual `SiLU(x + LN2(Linear2(SiLU(LN1(Linear1(x))))))`."""
        u = self.adicionar_silu(
            self.adicionar_linear_layernorm(entrada, bloco.w1, bloco.b1, bloco.ln1_g, bloco.ln1_b, f"{prefixo}_1"),
            f"{prefixo}_1",
        )
        v = self.adicionar_linear_layernorm(u, bloco.w2, bloco.b2, bloco.ln2_g, bloco.ln2_b, f"{prefixo}_2")
        soma = f"{prefixo}_soma"
        self.nos.append(helper.make_node("Add", [entrada, v], [soma]))
        return self.adicionar_silu(soma, f"{prefixo}_out")

    def adicionar_preprocessamento_isnan(
        self,
        entrada: str,
        mediana: np.ndarray,
        media: np.ndarray,
        desvio: np.ndarray,
        log_mask: np.ndarray,
        *,
        limite_z: float = 10.0,
        prefixo: str = "prep",
    ) -> tuple[str, str]:
        """Embute detecção `IsNaN`, imputação, `log1p`, `z-score` limitado e concatenação `[x_norm, is_nan]`."""
        c_med = self.adicionar_constante(f"{prefixo}_med", np.asarray(mediana, dtype=np.float32))
        c_mu = self.adicionar_constante(f"{prefixo}_mu", np.asarray(media, dtype=np.float32))
        c_sd = self.adicionar_constante(f"{prefixo}_sd", np.asarray(desvio, dtype=np.float32))
        c_lm = self.adicionar_constante(f"{prefixo}_lm", (np.asarray(log_mask) > 0.5).astype(np.bool_))
        c_zero = self.adicionar_constante(f"{prefixo}_zero", np.array(0.0, dtype=np.float32))
        c_um = self.adicionar_constante(f"{prefixo}_um", np.array(1.0, dtype=np.float32))
        c_lo = self.adicionar_constante(f"{prefixo}_lo", np.array(-limite_z, dtype=np.float32))
        c_hi = self.adicionar_constante(f"{prefixo}_hi", np.array(limite_z, dtype=np.float32))

        is_nan = f"{prefixo}_is_nan"
        x_clean = f"{prefixo}_x_clean"
        x_pos = f"{prefixo}_x_pos"
        x_pos1 = f"{prefixo}_x_pos1"
        x_log = f"{prefixo}_x_log"
        x_t = f"{prefixo}_x_t"
        x_cent = f"{prefixo}_x_cent"
        x_pad = f"{prefixo}_x_pad"
        x_norm = f"{prefixo}_x_norm"
        is_nan_f = f"{prefixo}_is_nan_f"
        h_in = f"{prefixo}_h_in"

        self.nos.append(helper.make_node("IsNaN", [entrada], [is_nan]))
        self.nos.append(helper.make_node("Where", [is_nan, c_med, entrada], [x_clean]))
        self.nos.append(helper.make_node("Clip", [x_clean, c_zero], [x_pos]))
        self.nos.append(helper.make_node("Add", [x_pos, c_um], [x_pos1]))
        self.nos.append(helper.make_node("Log", [x_pos1], [x_log]))
        self.nos.append(helper.make_node("Where", [c_lm, x_log, x_clean], [x_t]))
        self.nos.append(helper.make_node("Sub", [x_t, c_mu], [x_cent]))
        self.nos.append(helper.make_node("Div", [x_cent, c_sd], [x_pad]))
        self.nos.append(helper.make_node("Clip", [x_pad, c_lo, c_hi], [x_norm]))
        self.nos.append(helper.make_node("Cast", [is_nan], [is_nan_f], to=TensorProto.FLOAT))
        self.nos.append(helper.make_node("Concat", [x_norm, is_nan_f], [h_in], axis=1))
        return h_in, is_nan

    def adicionar_ancora_dinamica(
        self,
        entrada: str,
        indices_colunas: tuple[int, ...],
        logits_pesos: np.ndarray,
        *,
        fallback_escalar: float,
        aplicar_log1p: bool = False,
        prefixo: str = "anc",
    ) -> tuple[str, str]:
        """Adiciona âncora ponderada por precisão re-normalizada sobre os canais não-`NaN`."""
        logits = np.asarray(logits_pesos, dtype=np.float32)
        w_base = np.exp(logits - np.max(logits)).astype(np.float32)[None, :]

        c_idx = self.adicionar_constante(f"{prefixo}_idx", np.array(indices_colunas, dtype=np.int64))
        c_w = self.adicionar_constante(f"{prefixo}_w", w_base)
        c_zero = self.adicionar_constante(f"{prefixo}_zero", np.array(0.0, dtype=np.float32))
        c_eps = self.adicionar_constante(f"{prefixo}_eps", np.array(float(_EPS_PESO), dtype=np.float32))
        c_fb = self.adicionar_constante(f"{prefixo}_fb", np.array(fallback_escalar, dtype=np.float32))
        c_ax = self.adicionar_constante(f"{prefixo}_ax1", np.array([1], dtype=np.int64))

        sub = f"{prefixo}_sub"
        m_nan = f"{prefixo}_nan"
        m_val = f"{prefixo}_val"
        v_f = f"{prefixo}_vf"
        sub_z = f"{prefixo}_sub_z"
        self.nos.append(helper.make_node("Gather", [entrada, c_idx], [sub], axis=1))
        self.nos.append(helper.make_node("IsNaN", [sub], [m_nan]))
        self.nos.append(helper.make_node("Not", [m_nan], [m_val]))
        self.nos.append(helper.make_node("Cast", [m_val], [v_f], to=TensorProto.FLOAT))
        self.nos.append(helper.make_node("Where", [m_nan, c_zero, sub], [sub_z]))

        if aplicar_log1p:
            c_um = self.adicionar_constante(f"{prefixo}_um", np.array(1.0, dtype=np.float32))
            sub_p = f"{prefixo}_sub_p"
            sub_p1 = f"{prefixo}_sub_p1"
            sub_t = f"{prefixo}_sub_t"
            self.nos.append(helper.make_node("Clip", [sub_z, c_zero], [sub_p]))
            self.nos.append(helper.make_node("Add", [sub_p, c_um], [sub_p1]))
            self.nos.append(helper.make_node("Log", [sub_p1], [sub_t]))
        else:
            sub_t = sub_z

        w_eff = f"{prefixo}_weff"
        soma_w = f"{prefixo}_somaw"
        n_vivos = f"{prefixo}_nvivos"
        prod = f"{prefixo}_prod"
        num = f"{prefixo}_num"
        tem_vivo = f"{prefixo}_temvivo"
        den = f"{prefixo}_den"
        media = f"{prefixo}_media"
        ancora = f"{prefixo}_ancora"

        self.nos.append(helper.make_node("Mul", [c_w, v_f], [w_eff]))
        self.nos.append(helper.make_node("ReduceSum", [w_eff, c_ax], [soma_w], keepdims=1))
        self.nos.append(helper.make_node("ReduceSum", [v_f, c_ax], [n_vivos], keepdims=1))
        self.nos.append(helper.make_node("Mul", [sub_t, w_eff], [prod]))
        self.nos.append(helper.make_node("ReduceSum", [prod, c_ax], [num], keepdims=1))
        self.nos.append(helper.make_node("Greater", [soma_w, c_eps], [tem_vivo]))
        self.nos.append(helper.make_node("Max", [soma_w, c_eps], [den]))
        self.nos.append(helper.make_node("Div", [num, den], [media]))
        self.nos.append(helper.make_node("Where", [tem_vivo, media, c_fb], [ancora]))
        return ancora, n_vivos

    def finalizar_e_salvar(
        self,
        nome_grafo: str,
        entrada_info: onnx.ValueInfoProto,
        saida_info: onnx.ValueInfoProto,
        destino: Path,
    ) -> Path:
        """Valida o grafo via `onnx.checker` e grava atomicamente em disco (`opset 17`, `ir_version = 9`)."""
        grafo = helper.make_graph(
            self.nos,
            nome_grafo,
            [entrada_info],
            [saida_info],
            initializer=self.inits,
        )
        modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
        modelo.ir_version = 9
        onnx.checker.check_model(modelo)
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(".tmp.onnx")
        onnx.save(modelo, str(tmp))
        os.replace(tmp, destino)
        return destino


def inferir_sessao_onnx_cpu(
    caminho_onnx: Path,
    X: np.ndarray,
    *,
    tamanho_lote: int = 512,
) -> np.ndarray:
    """Executa inferência CPU single-thread em `onnxruntime` por mini-lotes mantendo baixo pico de RAM."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Entrada deve ser matriz 2D (N, n_features); recebido ndim={arr.ndim}.")

    opcoes = ort.SessionOptions()
    opcoes.intra_op_num_threads = 1
    opcoes.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(caminho_onnx), sess_options=opcoes, providers=["CPUExecutionProvider"])
    nome_in = sess.get_inputs()[0].name
    forma_out = sess.get_outputs()[0].shape

    if arr.shape[0] == 0:
        n_out = int(forma_out[1])
        return np.empty((0, n_out), dtype=np.float32)

    saidas: list[np.ndarray] = []
    for ini in range(0, arr.shape[0], tamanho_lote):
        bloco = np.ascontiguousarray(arr[ini : ini + tamanho_lote])
        saidas.append(np.asarray(sess.run(None, {nome_in: bloco})[0], dtype=np.float32))
    return np.concatenate(saidas, axis=0)


def auditar_artefato_onnx(
    caminho_onnx: Path,
    X_teste: np.ndarray,
    saida_ref: np.ndarray,
    *,
    tolerancia: float = 1e-4,
) -> ResultadoAuditoriaOnnx:
    """Audita integridade estrutural (`onnx.checker`, operador `IsNaN`), finitude e paridade em CPU."""
    modelo = onnx.load(str(caminho_onnx))
    onnx.checker.check_model(modelo)
    ops = {no.op_type for no in modelo.graph.node}
    contem_isnan = "IsNaN" in ops
    if not contem_isnan:
        raise ValueError(f"Artefato ONNX sem operador IsNaN nativo no grafo: {caminho_onnx}")

    t0 = time.perf_counter()
    saida_ort = inferir_sessao_onnx_cpu(caminho_onnx, X_teste)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    nao_finitos = int((~np.isfinite(saida_ort)).sum())
    if nao_finitos > 0:
        raise ValueError(f"Artefato ONNX produziu {nao_finitos} valores não finitos em {caminho_onnx}")

    erro_max = float(np.max(np.abs(np.asarray(saida_ref, dtype=np.float32) - saida_ort)))
    if erro_max > tolerancia:
        raise ValueError(
            f"Paridade ONNX violada em {caminho_onnx}: erro_max={erro_max:.3e} > tolerancia={tolerancia:.3e}"
        )

    return ResultadoAuditoriaOnnx(
        tamanho_bytes=caminho_onnx.stat().st_size,
        contem_isnan=contem_isnan,
        erro_max_paridade=erro_max,
        latencia_ms_p50=lat_ms,
        total_nao_finitos=nao_finitos,
    )
