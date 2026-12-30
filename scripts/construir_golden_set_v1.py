# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI idempotente para construir o Golden Set de Observações v1 (Fases A e B)."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime, timedelta

from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    DIR_DADOS,
    DIR_PARQUET_MALHA,
    DIR_PARQUET_OBSERVACOES,
)
from aresta_pipelines.observacoes.orquestrador_observacoes import (
    ConfiguracaoGoldenSet,
    construir_golden_set_v1,
)
from aresta_pipelines.producao.r2_sigv4 import executar_com_guarda_sentry


def _executar_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Constrói os 8+2 datasets do Golden Set Observacional v1 (Chuva, Secagem e Raios)."
    )
    parser.add_argument("--sem-onnx", action="store_true", help="Pula a exportação opcional da MLP ONNX.")
    parser.add_argument("--estimadores-xgb", type=int, default=120, help="Número de árvores do XGBoost Hurdle.")
    args = parser.parse_args()

    inicio_utc = datetime(
        DATA_INICIO_RECORTE_A.year, DATA_INICIO_RECORTE_A.month, DATA_INICIO_RECORTE_A.day, 0, 0, tzinfo=UTC
    )
    fim_utc = datetime(
        DATA_FIM_RECORTE_A.year, DATA_FIM_RECORTE_A.month, DATA_FIM_RECORTE_A.day, 0, 0, tzinfo=UTC
    ) + timedelta(days=1)

    cfg = ConfiguracaoGoldenSet(
        dir_observacoes=DIR_PARQUET_OBSERVACOES,
        caminho_pontos=DIR_PARQUET_MALHA / "pontos_recorte_a.parquet",
        dir_saida_datasets=DIR_DADOS / "parquet" / "observacoes_limpas",
        dir_saida_modelos=DIR_DADOS / "modelos" / "golden_set_v1",
        inicio_utc=inicio_utc,
        fim_utc=fim_utc,
        n_estimadores_xgb=args.estimadores_xgb,
        exportar_onnx=not args.sem_onnx,
    )
    resumo = construir_golden_set_v1(cfg)
    print(json.dumps(resumo, indent=2, ensure_ascii=False, default=str))


def main() -> None:
    executar_com_guarda_sentry(
        _executar_cli,
        dsn=os.environ.get("SENTRY_DSN"),
        servico="aresta-pipelines-golden-set",
        contexto="cli_construir_golden_set_v1",
    )


if __name__ == "__main__":
    main()
