# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI idempotente para treinar, auditar e exportar `mlp_raios_multihead_7d_v2.onnx`."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.configuracao import DIR_DADOS, DIR_MODELOS
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import gerar_splits_espaco_temporais
from aresta_pipelines.producao.r2_sigv4 import executar_com_guarda_sentry
from aresta_pipelines.raios.avaliacao_raios_5fold import (
    calcular_metricas_probabilisticas,
    exportar_pacote_modelo_raios_v2,
    resumir_faixas_ux_observadas,
)
from aresta_pipelines.raios.features_raios_7d import (
    COLUNAS_FEATURES_RAIOS_7D_V2,
    extrair_matriz_features_raios_v2,
)
from aresta_pipelines.raios.modelo_mlp_onnx import (
    forward_mlp_raios_v2_numpy,
    treinar_mlp_raios_v2_numpy,
)

SERVICO_SENTRY_RAIOS_V2 = "aresta-pipelines-treinar-raios-v2"
DATASET_PADRAO = DIR_DADOS / "parquet" / "raios_treino_6h_7d_v2.parquet"
DIR_MODELO_PADRAO = DIR_MODELOS / "previsao_raios_v2"


def _executar_cli() -> None:
    parser = argparse.ArgumentParser(description="Treina e exporta mlp_raios_multihead_7d_v2.onnx (6–168 h).")
    parser.add_argument("--dataset", type=Path, default=DATASET_PADRAO)
    parser.add_argument("--dir-saida", type=Path, default=DIR_MODELO_PADRAO)
    parser.add_argument("--epocas", type=int, default=12)
    parser.add_argument("--dim-oculta", type=int, default=128)
    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset de treino de raios v2 não encontrado: {args.dataset}")

    df = pl.read_parquet(args.dataset)
    X = extrair_matriz_features_raios_v2(df)
    y = np.column_stack(
        [
            df["y_25km_n2"].to_numpy().astype(np.float32),
            df["y_15km_n2"].to_numpy().astype(np.float32),
            df["y_25km_n10"].to_numpy().astype(np.float32),
        ]
    )

    ts_col = "bloco_utc" if "bloco_utc" in df.columns else "bloco_6h_utc"
    ts_s = df[ts_col].dt.epoch("s").to_numpy().astype(np.float64)
    splits = gerar_splits_espaco_temporais(
        df["latitude"].to_numpy(), df["longitude"].to_numpy(), ts_s, n_folds=5, embargo_dias=2
    )

    probs_oof_list, y_oof_list = [], []
    pesos_prod = None
    for k, (m_tr, m_va) in enumerate(splits):
        pesos_k = treinar_mlp_raios_v2_numpy(
            X[m_tr], y[m_tr], X[m_va], y[m_va], dim_oculta=args.dim_oculta, epocas=args.epocas, semente=42 + k
        )
        probs_oof_list.append(forward_mlp_raios_v2_numpy(X[m_va], pesos_k))
        y_oof_list.append(y[m_va])
        if k == 0:
            pesos_prod = pesos_k

    probs_st = np.vstack(probs_oof_list)
    y_st = np.vstack(y_oof_list)
    metricas: dict[str, object] = {
        "protocolo": "5-Fold Espaço-Temporal Estrito (±2 dias embargo)",
        "n_linhas_oof_st": int(len(y_st)),
        "global_st": {
            "25km_n2": calcular_metricas_probabilisticas(y_st[:, 0], probs_st[:, 0]),
            "15km_n2": calcular_metricas_probabilisticas(y_st[:, 1], probs_st[:, 1]),
            "25km_n10": calcular_metricas_probabilisticas(y_st[:, 2], probs_st[:, 2]),
        },
        "faixas_ux_global": resumir_faixas_ux_observadas(probs_st[:, 0], y_st[:, 0], y_st[:, 1], y_st[:, 2]),
    }

    assert pesos_prod is not None
    manifesto = exportar_pacote_modelo_raios_v2(
        pesos=pesos_prod,
        nomes_features=COLUNAS_FEATURES_RAIOS_7D_V2,
        X_auditoria=X[:2048],
        metricas_5fold=metricas,
        dir_saida=args.dir_saida,
    )
    print(json.dumps({"manifesto": manifesto, "metricas_resumo": metricas["global_st"]}, indent=2, ensure_ascii=False))


def main() -> None:
    executar_com_guarda_sentry(
        _executar_cli,
        dsn=os.environ.get("SENTRY_DSN"),
        servico=SERVICO_SENTRY_RAIOS_V2,
        contexto="cli_treinar_previsao_raios_v2",
    )


if __name__ == "__main__":
    main()
