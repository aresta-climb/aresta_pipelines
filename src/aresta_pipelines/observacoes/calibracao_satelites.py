# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Calibração individual por Quantile Mapping regional preservador de zeros (`0 -> 0`).

Corrige desvios sistemáticos regionais de produtos satelitais isolados (como o viés de `-15%` a
`-43%` do `INPE MERGE`) mantendo `0,0 mm` estritamente mapeado em `0,0 mm`, validado fora da amostra
em `GroupKFold(5)` por blocos espaciais de `0,5° × 0,5°` (~55 km) e serializado em JSON leve.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold

MACRO_REGIOES_UF: dict[str, str] = {
    "AC": "Norte",
    "AM": "Norte",
    "AP": "Norte",
    "PA": "Norte",
    "RO": "Norte",
    "RR": "Norte",
    "TO": "Norte",
    "AL": "Nordeste",
    "BA": "Nordeste",
    "CE": "Nordeste",
    "MA": "Nordeste",
    "PB": "Nordeste",
    "PE": "Nordeste",
    "PI": "Nordeste",
    "RN": "Nordeste",
    "SE": "Nordeste",
    "DF": "Centro-Oeste",
    "GO": "Centro-Oeste",
    "MS": "Centro-Oeste",
    "MT": "Centro-Oeste",
    "ES": "Sudeste",
    "MG": "Sudeste",
    "RJ": "Sudeste",
    "SP": "Sudeste",
    "PR": "Sul",
    "RS": "Sul",
    "SC": "Sul",
}

ORDEM_MACRO_REGIOES: tuple[str, ...] = (
    "Norte",
    "Nordeste",
    "Centro-Oeste",
    "Sudeste",
    "Sul",
    "Outro",
)


def classificar_macro_regiao(uf: str) -> str:
    """Mapeia sigla de UF brasileira para sua macro-região oficial (`Outro` se desconhecida)."""
    return MACRO_REGIOES_UF.get(uf.strip().upper(), "Outro")


def atribuir_blocos_espaciais_0p5(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Atribui cada coordenada ao bloco espacial de `0,5° × 0,5°` (~55 km) para CV sem vazamento."""
    by = np.floor(lats.astype(np.float64) * 2.0).astype(np.int64)
    bx = np.floor(lons.astype(np.float64) * 2.0).astype(np.int64)
    return np.array([f"{y}_{x}" for y, x in zip(by, bx, strict=True)], dtype=object)


def _ajustar_curva_qm(x: np.ndarray, y: np.ndarray, n_quantis: int) -> dict[str, Any]:
    pos = x > 0.0
    x_pos = x[pos]
    y_pos = y[pos]
    probs = np.linspace(0.0, 1.0, n_quantis)
    qx = np.quantile(x_pos, probs)
    qy = np.quantile(y_pos, probs)
    # Garantir monotonicidade estrita nos nós de entrada para interpolação limpa
    qx_unicos, idx = np.unique(qx, return_index=True)
    qy_unicos = qy[idx]
    fator_cauda = float(qy_unicos[-1] / qx_unicos[-1]) if qx_unicos[-1] > 0.0 else 1.0
    return {
        "qx": [0.0, *[float(v) for v in qx_unicos]],
        "qy": [0.0, *[float(v) for v in qy_unicos]],
        "fator_cauda": fator_cauda,
    }


def ajustar_qm_regional(
    x: np.ndarray,
    y: np.ndarray,
    regioes: np.ndarray,
    n_quantis: int = 101,
    min_positivos_regiao: int = 20,
) -> dict[str, Any]:
    """Ajusta curvas Quantile Mapping por macro-região + curva nacional de contingência."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    reg_arr = np.asarray(regioes, dtype=object)

    curvas: dict[str, dict[str, Any]] = {"Nacional": _ajustar_curva_qm(x_arr, y_arr, n_quantis)}
    for reg in sorted({str(r) for r in reg_arr}):
        m = reg_arr == reg
        if int(np.sum(x_arr[m] > 0.0)) >= min_positivos_regiao:
            curvas[reg] = _ajustar_curva_qm(x_arr[m], y_arr[m], n_quantis)
    return {"versao": "qm_regional_v1", "n_quantis": n_quantis, "curvas": curvas}


def aplicar_qm_regional(
    x: np.ndarray,
    regioes: np.ndarray,
    modelo: dict[str, Any],
) -> np.ndarray:
    """Aplica o Quantile Mapping regional preservando estritamente `0,0 -> 0,0`."""
    x_arr = np.asarray(x, dtype=np.float64)
    reg_arr = np.asarray(regioes, dtype=object)
    saida = np.zeros_like(x_arr, dtype=np.float64)
    curvas = modelo["curvas"]
    curva_nacional = curvas["Nacional"]

    for reg in {str(r) for r in reg_arr}:
        curva = curvas.get(reg, curva_nacional)
        qx = np.asarray(curva["qx"], dtype=np.float64)
        qy = np.asarray(curva["qy"], dtype=np.float64)
        fator = float(curva["fator_cauda"])
        m = (reg_arr == reg) & (x_arr > 0.0)
        vals = x_arr[m]
        interp = np.interp(vals, qx, qy)
        acima = vals > qx[-1]
        interp[acima] = vals[acima] * fator
        saida[m] = np.clip(interp, 0.0, None)
    return saida


def calibrar_serie_5fold_espacial(
    df: pl.DataFrame,
    coluna_entrada: str,
    coluna_alvo: str = "chuva_obs_mm",
    n_splits: int = 5,
    n_quantis: int = 101,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Executa calibração Quantile Mapping regional 5-Fold espacial e retorna OOF + artefato final."""
    x = df[coluna_entrada].cast(pl.Float64).fill_null(0.0).to_numpy()
    y = df[coluna_alvo].cast(pl.Float64).fill_null(0.0).to_numpy()
    regioes = np.array([classificar_macro_regiao(u) for u in df["uf"].to_list()], dtype=object)
    blocos = atribuir_blocos_espaciais_0p5(df["latitude"].to_numpy(), df["longitude"].to_numpy())

    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(df.height, dtype=np.float64)
    for idx_tr, idx_va in gkf.split(x, y, groups=blocos):
        modelo_fold = ajustar_qm_regional(x[idx_tr], y[idx_tr], regioes[idx_tr], n_quantis=n_quantis)
        oof[idx_va] = aplicar_qm_regional(x[idx_va], regioes[idx_va], modelo_fold)

    artefato_final = ajustar_qm_regional(x, y, regioes, n_quantis=n_quantis)
    df_out = df.with_columns(
        pl.Series("macro_regiao", regioes.tolist(), dtype=pl.String),
        pl.Series("chuva_calibrada_mm", oof, dtype=pl.Float64),
    )
    return df_out, artefato_final


def salvar_artefato_qm_json(modelo: dict[str, Any], destino: Path) -> Path:
    """Persiste atomicamente o artefato JSON do Quantile Mapping regional."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(f"{destino.suffix}.tmp")
    tmp.write_text(json.dumps(modelo, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, destino)
    return destino


def carregar_artefato_qm_json(caminho: Path) -> dict[str, Any]:
    """Carrega o artefato JSON do Quantile Mapping regional."""
    return json.loads(caminho.read_text(encoding="utf-8"))
