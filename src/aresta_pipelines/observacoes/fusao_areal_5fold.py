# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Fusão areal causal 5-Fold (`combinado_areal_0p10_v1`) com XGBoost Hurdle + fallback + MLP ONNX.

Treina e valida estritamente fora da amostra via `GroupKFold(5)` por blocos espaciais `0,5° × 0,5°`
usando apenas entradas causais `(t-1, t)`:
- Perfil principal (`com_merge`): `INPE MERGE + PARDIG-NRT + GOES-19 GLM` + contexto espaço-temporal.
- Perfil contingência (`satelite_puro`): `PARDIG-NRT + NASA IMERG Late + GOES-19 GLM` (acionado com
  reporte ao Sentry quando `INPE MERGE` estiver indisponível).
- Exportador opcional `MLP Residual ONNX` para inferência CPU ultraleve (`onnxruntime`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import polars as pl
import xgboost as xgb
from onnx import TensorProto, helper, numpy_helper
from sklearn.model_selection import GroupKFold

from aresta_pipelines.observacoes.calibracao_satelites import (
    ORDEM_MACRO_REGIOES,
    atribuir_blocos_espaciais_0p5,
    classificar_macro_regiao,
)
from aresta_pipelines.producao.r2_sigv4 import relatar_erro_sentry

FEATURES_BASE_COM_MERGE: tuple[str, ...] = (
    "merge_mm",
    "merge_lag1_mm",
    "pardig_mm",
    "pardig_lag1_mm",
    "glm_flashes_25km",
    "glm_lag1_25km",
)

FEATURES_BASE_SATELITE_PURO: tuple[str, ...] = (
    "pardig_mm",
    "pardig_lag1_mm",
    "imerg_mm",
    "imerg_lag1_mm",
    "imerg_qualidade",
    "glm_flashes_25km",
    "glm_lag1_25km",
)

LIMIARES_PROBABILIDADE_MM: tuple[tuple[str, float], ...] = (
    ("prob_chuva_0p2mm", 0.2),
    ("prob_chuva_2mm", 2.0),
    ("prob_chuva_10mm", 10.0),
)

_INDICE_MACRO = {nome: float(i) for i, nome in enumerate(ORDEM_MACRO_REGIOES)}


def _montar_matriz_features(df: pl.DataFrame, colunas_base: tuple[str, ...]) -> np.ndarray:
    horas = df["hora_utc_int"].cast(pl.Float64).to_numpy()
    ang = 2.0 * math.pi * (horas / 24.0)
    macros = np.array(
        [_INDICE_MACRO[classificar_macro_regiao(u)] for u in df["uf"].to_list()],
        dtype=np.float32,
    )
    cols = [df[c].cast(pl.Float32).fill_null(0.0).to_numpy() for c in colunas_base]
    cols.extend(
        [
            np.sin(ang).astype(np.float32),
            np.cos(ang).astype(np.float32),
            df["latitude"].cast(pl.Float32).to_numpy(),
            df["longitude"].cast(pl.Float32).to_numpy(),
            macros,
        ]
    )
    return np.column_stack(cols)


def _garantir_monotonicidade_probs(
    p02: np.ndarray,
    p2: np.ndarray,
    p10: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p02_c = np.clip(p02, 0.0, 1.0)
    p2_c = np.minimum(np.clip(p2, 0.0, 1.0), p02_c)
    p10_c = np.minimum(np.clip(p10, 0.0, 1.0), p2_c)
    return p02_c, p2_c, p10_c


def _treinar_hurdle_xgb(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    n_estimadores: int,
    seed: int = 42,
) -> dict[str, Any]:
    modelos: dict[str, Any] = {}
    for nome_prob, limiar in LIMIARES_PROBABILIDADE_MM:
        y_bin = (y_tr >= limiar).astype(np.int32)
        clf = xgb.XGBClassifier(
            n_estimators=n_estimadores,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(x_tr, y_bin)
        modelos[nome_prob] = clf

    pos = y_tr >= 0.2
    reg = xgb.XGBRegressor(
        n_estimators=n_estimadores,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    reg.fit(x_tr[pos], np.log1p(y_tr[pos]))
    modelos["reg_intensidade"] = reg

    # Correção de viés de Jensen (Duan smearing) ajustada estritamente no fold de treino
    p02_tr = np.clip(modelos["prob_chuva_0p2mm"].predict_proba(x_tr)[:, 1], 0.0, 1.0)
    bruto_tr = np.clip(p02_tr * np.expm1(np.clip(reg.predict(x_tr), 0.0, 7.0)), 0.0, None)
    soma_bruta = float(np.sum(bruto_tr))
    modelos["fator_jensen"] = float(np.sum(y_tr) / soma_bruta) if soma_bruta > 0.0 else 1.0
    return modelos


def _prever_hurdle_xgb(modelos: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    p02 = modelos["prob_chuva_0p2mm"].predict_proba(x)[:, 1]
    p2 = modelos["prob_chuva_2mm"].predict_proba(x)[:, 1]
    p10 = modelos["prob_chuva_10mm"].predict_proba(x)[:, 1]
    p02_c, p2_c, p10_c = _garantir_monotonicidade_probs(p02, p2, p10)
    intensidade = np.expm1(np.clip(modelos["reg_intensidade"].predict(x), 0.0, 7.0))
    fator_jensen = float(modelos["fator_jensen"])
    chuva = np.clip(p02_c * intensidade * fator_jensen, 0.0, None)
    return {
        "chuva_mm": chuva,
        "prob_chuva_0p2mm": p02_c,
        "prob_chuva_2mm": p2_c,
        "prob_chuva_10mm": p10_c,
    }


def _salvar_modelos_perfil(modelos: dict[str, Any], dir_perfil: Path) -> None:
    dir_perfil.mkdir(parents=True, exist_ok=True)
    for nome, estimador in modelos.items():
        if nome == "fator_jensen":
            continue
        destino = dir_perfil / f"{nome}.ubj"
        tmp = dir_perfil / f"{nome}.tmp.ubj"
        estimador.save_model(str(tmp))
        os.replace(tmp, destino)
    arq_cal = dir_perfil / "calibracao.json"
    tmp_cal = dir_perfil / "calibracao.tmp.json"
    tmp_cal.write_text(
        json.dumps({"fator_jensen": float(modelos["fator_jensen"])}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_cal, arq_cal)


def _carregar_modelos_perfil(dir_perfil: Path) -> dict[str, Any]:
    modelos: dict[str, Any] = {}
    for nome_prob, _ in LIMIARES_PROBABILIDADE_MM:
        clf = xgb.XGBClassifier()
        clf.load_model(str(dir_perfil / f"{nome_prob}.ubj"))
        modelos[nome_prob] = clf
    reg = xgb.XGBRegressor()
    reg.load_model(str(dir_perfil / "reg_intensidade.ubj"))
    modelos["reg_intensidade"] = reg
    cal = json.loads((dir_perfil / "calibracao.json").read_text(encoding="utf-8"))
    modelos["fator_jensen"] = float(cal["fator_jensen"])
    return modelos


def _avaliar_perfil_5fold(
    df: pl.DataFrame,
    colunas_base: tuple[str, ...],
    modo_nome: str,
    blocos: np.ndarray,
    n_splits: int,
    n_estimadores: int,
    dir_perfil: Path,
) -> tuple[pl.DataFrame, dict[str, float]]:
    x = _montar_matriz_features(df, colunas_base)
    y = df["chuva_obs_mm"].cast(pl.Float64).to_numpy()
    gkf = GroupKFold(n_splits=n_splits)

    oof_chuva = np.zeros(df.height, dtype=np.float64)
    oof_p02 = np.zeros(df.height, dtype=np.float64)
    oof_p2 = np.zeros(df.height, dtype=np.float64)
    oof_p10 = np.zeros(df.height, dtype=np.float64)

    for idx_tr, idx_va in gkf.split(x, y, groups=blocos):
        mod = _treinar_hurdle_xgb(x[idx_tr], y[idx_tr], n_estimadores=n_estimadores)
        prev = _prever_hurdle_xgb(mod, x[idx_va])
        oof_chuva[idx_va] = prev["chuva_mm"]
        oof_p02[idx_va] = prev["prob_chuva_0p2mm"]
        oof_p2[idx_va] = prev["prob_chuva_2mm"]
        oof_p10[idx_va] = prev["prob_chuva_10mm"]

    modelos_final = _treinar_hurdle_xgb(x, y, n_estimadores=n_estimadores)
    _salvar_modelos_perfil(modelos_final, dir_perfil)

    r_val = float(np.corrcoef(y, oof_chuva)[0, 1])
    mae_val = float(np.mean(np.abs(y - oof_chuva)))
    vies_val = float(np.sum(oof_chuva) / np.sum(y))
    df_oof = df.with_columns(
        pl.Series("chuva_mm", oof_chuva, dtype=pl.Float64),
        pl.Series("prob_chuva_0p2mm", oof_p02, dtype=pl.Float64),
        pl.Series("prob_chuva_2mm", oof_p2, dtype=pl.Float64),
        pl.Series("prob_chuva_10mm", oof_p10, dtype=pl.Float64),
        pl.lit(modo_nome).alias("modo_fusao"),
    )
    return df_oof, {
        "correlacao_r": round(r_val, 4),
        "mae_mm": round(mae_val, 4),
        "vies_multiplicativo": round(vies_val, 4),
    }


def treinar_fusao_areal_5fold(
    df: pl.DataFrame,
    dir_modelos: Path,
    n_splits: int = 5,
    n_estimadores: int = 120,
) -> dict[str, Any]:
    """Treina os perfis `com_merge` e `satelite_puro` em 5-Fold espacial e grava artefatos `.ubj`."""
    blocos = atribuir_blocos_espaciais_0p5(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    oof_merge, met_merge = _avaliar_perfil_5fold(
        df=df,
        colunas_base=FEATURES_BASE_COM_MERGE,
        modo_nome="com_merge",
        blocos=blocos,
        n_splits=n_splits,
        n_estimadores=n_estimadores,
        dir_perfil=dir_modelos / "com_merge",
    )
    oof_sat, met_sat = _avaliar_perfil_5fold(
        df=df,
        colunas_base=FEATURES_BASE_SATELITE_PURO,
        modo_nome="satelite_puro",
        blocos=blocos,
        n_splits=n_splits,
        n_estimadores=n_estimadores,
        dir_perfil=dir_modelos / "satelite_puro",
    )
    manifesto = {"versao": "xgboost_hurdle_causal_v1", "com_merge": met_merge, "satelite_puro": met_sat}
    arq_man = dir_modelos / "manifesto.json"
    tmp_man = dir_modelos / "manifesto.tmp.json"
    tmp_man.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_man, arq_man)
    return {
        "oof_com_merge": oof_merge,
        "oof_satelite_puro": oof_sat,
        "metricas_oof": {"com_merge": met_merge, "satelite_puro": met_sat},
    }


def prever_fusao_operacional(
    df: pl.DataFrame,
    dir_modelos: Path,
    merge_disponivel: bool = True,
    dsn_sentry: str | None = None,
) -> pl.DataFrame:
    """Executa inferência operacional escolhendo `com_merge` ou acionando `satelite_puro` com alerta Sentry."""
    if merge_disponivel:
        modo = "com_merge"
        colunas = FEATURES_BASE_COM_MERGE
    else:
        modo = "satelite_puro"
        colunas = FEATURES_BASE_SATELITE_PURO
        relatar_erro_sentry(
            dsn=dsn_sentry,
            servico="aresta_pipelines",
            contexto="fallback_satelite_puro",
            erro=RuntimeWarning("INPE MERGE indisponível; acionado fallback Satélite Puro Causal."),
            nivel="warning",
        )
    modelos = _carregar_modelos_perfil(dir_modelos / modo)
    prev = _prever_hurdle_xgb(modelos, _montar_matriz_features(df, colunas))
    return df.with_columns(
        pl.Series("chuva_mm", prev["chuva_mm"], dtype=pl.Float64),
        pl.Series("prob_chuva_0p2mm", prev["prob_chuva_0p2mm"], dtype=pl.Float64),
        pl.Series("prob_chuva_2mm", prev["prob_chuva_2mm"], dtype=pl.Float64),
        pl.Series("prob_chuva_10mm", prev["prob_chuva_10mm"], dtype=pl.Float64),
        pl.lit(modo).alias("modo_fusao"),
    )


def _sigmoide(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def treinar_e_exportar_mlp_onnx(
    df: pl.DataFrame,
    destino_onnx: Path,
    epocas: int = 80,
    taxa_aprendizado: float = 0.02,
    seed: int = 42,
) -> dict[str, Any]:
    """Treina uma MLP Residual multi-cabeça em NumPy (sem PyTorch) e exporta grafo ONNX opset-17 para CPU."""
    x_raw = _montar_matriz_features(df, FEATURES_BASE_COM_MERGE).astype(np.float32)
    y_mm = df["chuva_obs_mm"].cast(pl.Float32).to_numpy()
    y_log = np.log1p(y_mm)
    y_bins = np.column_stack([(y_mm >= lim).astype(np.float32) for _, lim in LIMIARES_PROBABILIDADE_MM])

    media = x_raw.mean(axis=0).astype(np.float32)
    desvio = np.where(x_raw.std(axis=0) > 1e-6, x_raw.std(axis=0), 1.0).astype(np.float32)
    x = (x_raw - media) / desvio

    # Conexão residual direta da média log1p(MERGE, PARDIG)
    base_res = np.log1p(np.clip(0.5 * (x_raw[:, 0] + x_raw[:, 2]), 0.0, None)).astype(np.float32)

    rng = np.random.default_rng(seed)
    d_in, d_h1, d_h2, d_out = x.shape[1], 32, 16, 4
    w1 = (rng.standard_normal((d_in, d_h1)) * math.sqrt(2.0 / d_in)).astype(np.float32)
    b1 = np.zeros(d_h1, dtype=np.float32)
    w2 = (rng.standard_normal((d_h1, d_h2)) * math.sqrt(2.0 / d_h1)).astype(np.float32)
    b2 = np.zeros(d_h2, dtype=np.float32)
    w3 = (rng.standard_normal((d_h2, d_out)) * math.sqrt(2.0 / d_h2)).astype(np.float32)
    b3 = np.zeros(d_out, dtype=np.float32)

    params = [w1, b1, w2, b2, w3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    n = float(len(x))

    for passo in range(1, epocas + 1):
        z1 = x @ w1 + b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ w2 + b2
        a2 = np.maximum(0.0, z2)
        out = a2 @ w3 + b3

        pred_log = base_res + out[:, 0]
        probs = _sigmoide(out[:, 1:])

        d_out_grad = np.zeros_like(out)
        d_out_grad[:, 0] = (2.0 / n) * (pred_log - y_log)
        d_out_grad[:, 1:] = (1.0 / n) * (probs - y_bins)

        g_w3 = a2.T @ d_out_grad
        g_b3 = d_out_grad.sum(axis=0)
        d_a2 = d_out_grad @ w3.T
        d_z2 = d_a2 * (z2 > 0.0)
        g_w2 = a1.T @ d_z2
        g_b2 = d_z2.sum(axis=0)
        d_a1 = d_z2 @ w2.T
        d_z1 = d_a1 * (z1 > 0.0)
        g_w1 = x.T @ d_z1
        g_b1 = d_z1.sum(axis=0)

        grads = [g_w1, g_b1, g_w2, g_b2, g_w3, g_b3]
        for idx, (p, g) in enumerate(zip(params, grads, strict=True)):
            m_adam[idx] = 0.9 * m_adam[idx] + 0.1 * g
            v_adam[idx] = 0.999 * v_adam[idx] + 0.001 * (g * g)
            m_hat = m_adam[idx] / (1.0 - 0.9**passo)
            v_hat = v_adam[idx] / (1.0 - 0.999**passo)
            p -= (taxa_aprendizado * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

    # Forward de referência em NumPy para checagem de paridade numérica
    out_ref = np.maximum(0.0, np.maximum(0.0, x @ w1 + b1) @ w2 + b2) @ w3 + b3
    out_ref[:, 0] += base_res

    # Exportar grafo ONNX opset-17 (recebe `entrada` bruta e `base_res`, padroniza internamente)
    inits = [
        numpy_helper.from_array(media, name="media"),
        numpy_helper.from_array(desvio, name="desvio"),
        numpy_helper.from_array(w1, name="w1"),
        numpy_helper.from_array(b1, name="b1"),
        numpy_helper.from_array(w2, name="w2"),
        numpy_helper.from_array(b2, name="b2"),
        numpy_helper.from_array(w3, name="w3"),
        numpy_helper.from_array(b3, name="b3"),
        numpy_helper.from_array(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), name="mascara_res"),
    ]
    nos = [
        helper.make_node("Sub", ["entrada", "media"], ["x_cent"]),
        helper.make_node("Div", ["x_cent", "desvio"], ["x_norm"]),
        helper.make_node("MatMul", ["x_norm", "w1"], ["mm1"]),
        helper.make_node("Add", ["mm1", "b1"], ["z1"]),
        helper.make_node("Relu", ["z1"], ["a1"]),
        helper.make_node("MatMul", ["a1", "w2"], ["mm2"]),
        helper.make_node("Add", ["mm2", "b2"], ["z2"]),
        helper.make_node("Relu", ["z2"], ["a2"]),
        helper.make_node("MatMul", ["a2", "w3"], ["mm3"]),
        helper.make_node("Add", ["mm3", "b3"], ["bruto"]),
        helper.make_node("Mul", ["base_res", "mascara_res"], ["res_vec"]),
        helper.make_node("Add", ["bruto", "res_vec"], ["saida"]),
    ]
    grafo = helper.make_graph(
        nos,
        "mlp_residual_causal_v1",
        [
            helper.make_tensor_value_info("entrada", TensorProto.FLOAT, [None, d_in]),
            helper.make_tensor_value_info("base_res", TensorProto.FLOAT, [None, 1]),
        ],
        [helper.make_tensor_value_info("saida", TensorProto.FLOAT, [None, d_out])],
        initializer=inits,
    )
    modelo_onnx = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo_onnx.ir_version = 9
    onnx.checker.check_model(modelo_onnx)

    destino_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = destino_onnx.with_suffix(".tmp.onnx")
    onnx.save(modelo_onnx, str(tmp_onnx))
    os.replace(tmp_onnx, destino_onnx)

    sess = ort.InferenceSession(str(destino_onnx), providers=["CPUExecutionProvider"])
    out_onnx = sess.run(["saida"], {"entrada": x_raw, "base_res": base_res[:, None]})[0]
    erro_max = float(np.max(np.abs(out_ref - out_onnx)))
    chuva_pred = np.expm1(np.clip(out_onnx[:, 0], 0.0, 7.0))
    corr = float(np.corrcoef(y_mm, chuva_pred)[0, 1])

    return {
        "caminho_onnx": str(destino_onnx),
        "tamanho_bytes": destino_onnx.stat().st_size,
        "erro_max_paridade": erro_max,
        "correlacao_treino": round(corr, 4),
    }


def prever_mlp_onnx(df: pl.DataFrame, caminho_onnx: Path) -> pl.DataFrame:
    """Executa inferência CPU leve da `MLP Residual ONNX` retornando lâmina e probabilidades calibradas."""
    x_raw = _montar_matriz_features(df, FEATURES_BASE_COM_MERGE).astype(np.float32)
    base_res = np.log1p(np.clip(0.5 * (x_raw[:, 0] + x_raw[:, 2]), 0.0, None)).astype(np.float32)
    sess = ort.InferenceSession(str(caminho_onnx), providers=["CPUExecutionProvider"])
    out = sess.run(["saida"], {"entrada": x_raw, "base_res": base_res[:, None]})[0]

    p02, p2, p10 = _garantir_monotonicidade_probs(
        _sigmoide(out[:, 1]),
        _sigmoide(out[:, 2]),
        _sigmoide(out[:, 3]),
    )
    chuva = np.clip(np.expm1(np.clip(out[:, 0], 0.0, 7.0)), 0.0, None)
    return df.with_columns(
        pl.Series("chuva_mm", chuva.astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_0p2mm", p02.astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_2mm", p2.astype(np.float64), dtype=pl.Float64),
        pl.Series("prob_chuva_10mm", p10.astype(np.float64), dtype=pl.Float64),
        pl.lit("mlp_onnx").alias("modo_fusao"),
    )
