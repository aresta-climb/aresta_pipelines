# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI idempotente para treinar, auditar e exportar `consenso_secagem_v1_mlp_onnx.onnx`."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.configuracao import DIR_DADOS, DIR_MODELOS
from aresta_pipelines.consenso.consenso_secagem_onnx import (
    exportar_consenso_secagem_para_onnx,
    forward_consenso_secagem_numpy,
    treinar_consenso_secagem_numpy,
)
from aresta_pipelines.consenso.pilares_canonicos import (
    COLUNAS_SECAGEM_86,
    extrair_matriz_features_por_contrato,
)
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import auditar_artefato_onnx
from aresta_pipelines.producao.r2_sigv4 import executar_com_guarda_sentry

DATASET_PADRAO = DIR_DADOS / "parquet" / "consenso_secagem_v1_3h.parquet"
DIR_SAIDA_PADRAO = DIR_MODELOS / "consenso_v1"
PASTA_CONSENSO = Path(__file__).resolve().parents[1] / "src" / "aresta_pipelines" / "consenso"
GUIA_ONNX = Path(__file__).resolve().parents[1] / "src" / "aresta_pipelines" / "modelos_onnx" / "arquitetura_mlp_multihead_onnx.md"


def _executar_cli() -> None:
    parser = argparse.ArgumentParser(description="Treina e exporta consenso_secagem_v1_mlp_onnx.onnx.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PADRAO)
    parser.add_argument("--dir-saida", type=Path, default=DIR_SAIDA_PADRAO)
    parser.add_argument("--dim-oculta", type=int, default=128)
    parser.add_argument("--epocas", type=int, default=20)
    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset de secagem não encontrado: {args.dataset}")

    df = pl.read_parquet(args.dataset)
    X = extrair_matriz_features_por_contrato(df, COLUNAS_SECAGEM_86)
    Y = np.column_stack(
        [df[c].cast(pl.Float32).fill_null(float("nan")).to_numpy() for c in ("t_obs", "td_obs", "w_obs", "rad_obs_3h")]
    )
    M = np.isfinite(Y).astype(np.float32)
    Y_clean = np.nan_to_num(Y, nan=0.0)

    pesos = treinar_consenso_secagem_numpy(X, Y_clean, M, dim_oculta=args.dim_oculta, epocas=args.epocas)
    destino = exportar_consenso_secagem_para_onnx(pesos, args.dir_saida / "consenso_secagem_v1_mlp_onnx.onnx")
    audit = auditar_artefato_onnx(destino, X[:2048], forward_consenso_secagem_numpy(X[:2048], pesos))

    shutil.copy2(PASTA_CONSENSO / "consenso_secagem_v1_mlp_onnx.md", args.dir_saida / "consenso_secagem_v1_mlp_onnx.md")
    shutil.copy2(GUIA_ONNX, args.dir_saida / GUIA_ONNX.name)
    manifesto = {
        "versao": "consenso_secagem_v1_mlp_onnx",
        "n_linhas": int(len(X)),
        "features": list(COLUNAS_SECAGEM_86),
        "auditoria_onnx": audit.__dict__,
    }
    arq_man = args.dir_saida / "manifesto_secagem_v1.json"
    tmp_man = args.dir_saida / "manifesto_secagem_v1.tmp.json"
    tmp_man.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_man, arq_man)
    print(json.dumps(manifesto, indent=2, ensure_ascii=False))


def main() -> None:
    executar_com_guarda_sentry(
        _executar_cli,
        dsn=os.environ.get("SENTRY_DSN"),
        servico="aresta-pipelines-consenso-secagem-v1",
        contexto="cli_treinar_consenso_secagem_v1",
    )


if __name__ == "__main__":
    main()
