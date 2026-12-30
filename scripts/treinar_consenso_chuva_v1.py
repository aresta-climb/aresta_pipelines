# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI idempotente para treinar, auditar e exportar `consenso_chuva_{6h|24h}_v1_mlp_onnx.onnx`."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import polars as pl

from aresta_pipelines.configuracao import DIR_DADOS, DIR_MODELOS
from aresta_pipelines.consenso.consenso_chuva_onnx import (
    exportar_consenso_chuva_para_onnx,
    forward_consenso_chuva_numpy,
    treinar_consenso_chuva_numpy,
)
from aresta_pipelines.consenso.pilares_canonicos import (
    COLUNAS_CHUVA_6H_107,
    COLUNAS_CHUVA_24H_86,
    extrair_matriz_features_por_contrato,
)
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import auditar_artefato_onnx
from aresta_pipelines.producao.r2_sigv4 import executar_com_guarda_sentry

DIR_SAIDA_PADRAO = DIR_MODELOS / "consenso_v1"
PASTA_CONSENSO = Path(__file__).resolve().parents[1] / "src" / "aresta_pipelines" / "consenso"
GUIA_ONNX = Path(__file__).resolve().parents[1] / "src" / "aresta_pipelines" / "modelos_onnx" / "arquitetura_mlp_multihead_onnx.md"


def _executar_cli() -> None:
    parser = argparse.ArgumentParser(description="Treina e exporta consenso_chuva_{6h|24h}_v1_mlp_onnx.onnx.")
    parser.add_argument("--escala", choices=("6h", "24h"), default="6h")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--dir-saida", type=Path, default=DIR_SAIDA_PADRAO)
    parser.add_argument("--dim-oculta", type=int, default=128)
    parser.add_argument("--epocas", type=int, default=20)
    args = parser.parse_args()

    dataset = args.dataset or (DIR_DADOS / "parquet" / f"consenso_chuva_{args.escala}_v1.parquet")
    if not dataset.exists():
        raise FileNotFoundError(f"Dataset de consenso de chuva não encontrado: {dataset}")

    colunas = COLUNAS_CHUVA_6H_107 if args.escala == "6h" else COLUNAS_CHUVA_24H_86
    df = pl.read_parquet(dataset)
    X = extrair_matriz_features_por_contrato(df, colunas)
    y = df["chuva_obs_mm"].cast(pl.Float32).to_numpy()

    corte = max(1, int(len(X) * 0.85))
    pesos = treinar_consenso_chuva_numpy(
        X[:corte],
        y[:corte],
        X[corte:],
        y[corte:],
        escala=args.escala,
        dim_oculta=args.dim_oculta,
        epocas=args.epocas,
    )
    nome_mod = f"consenso_chuva_{args.escala}_v1_mlp_onnx"
    destino = exportar_consenso_chuva_para_onnx(pesos, args.dir_saida / f"{nome_mod}.onnx")
    audit = auditar_artefato_onnx(destino, X[:2048], forward_consenso_chuva_numpy(X[:2048], pesos))

    shutil.copy2(PASTA_CONSENSO / f"{nome_mod}.md", args.dir_saida / f"{nome_mod}.md")
    shutil.copy2(GUIA_ONNX, args.dir_saida / GUIA_ONNX.name)
    manifesto = {
        "versao": nome_mod,
        "escala": args.escala,
        "n_linhas": int(len(X)),
        "features": list(colunas),
        "auditoria_onnx": audit.__dict__,
    }
    arq_man = args.dir_saida / f"manifesto_chuva_{args.escala}_v1.json"
    tmp_man = args.dir_saida / f"manifesto_chuva_{args.escala}_v1.tmp.json"
    tmp_man.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_man, arq_man)
    print(json.dumps(manifesto, indent=2, ensure_ascii=False))


def main() -> None:
    executar_com_guarda_sentry(
        _executar_cli,
        dsn=os.environ.get("SENTRY_DSN"),
        servico="aresta-pipelines-consenso-chuva-v1",
        contexto="cli_treinar_consenso_chuva_v1",
    )


if __name__ == "__main__":
    main()
