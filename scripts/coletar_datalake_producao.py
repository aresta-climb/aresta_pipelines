# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI da coleta contínua (30 min + sincronização diária CHIRPS) para o R2 / Drive."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from aresta_pipelines.producao.coletor_ensemble_api import URL_ENSEMBLE_API_PADRAO
from aresta_pipelines.producao.drive_tar_append import ClienteGoogleDriveOAuth
from aresta_pipelines.producao.orquestrador_producao import (
    SERVICO_SENTRY_PRODUCAO,
    ConfiguracaoExecucaoProducao,
    executar_ciclo_producao,
)
from aresta_pipelines.producao.r2_sigv4 import (
    BUCKET_HISTORICO_PADRAO,
    ClienteR2SigV4,
    executar_com_guarda_sentry,
)


def _exigir_env(nome: str) -> str:
    valor = os.environ.get(nome, "").strip()
    if not valor:
        raise RuntimeError(f"Variável de ambiente obrigatória ausente: {nome}")
    return valor


def _executar_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Coleta incremental do Data Lake estendido (R2 v2 + append TAR Drive para CHIRPS)."
    )
    parser.add_argument(
        "--somente-chirps",
        action="store_true",
        help="Executa exclusivamente a sincronização diária do CHIRPS com append no .tar do Google Drive.",
    )
    args = parser.parse_args()

    cliente_r2 = ClienteR2SigV4(
        account_id=_exigir_env("R2_DINAMICO_ACCOUNT_ID"),
        access_key_id=_exigir_env("R2_DINAMICO_ACCESS_KEY_ID"),
        secret_access_key=_exigir_env("R2_DINAMICO_SECRET_ACCESS_KEY"),
        bucket=os.environ.get("R2_BUCKET_HISTORICO", "").strip() or BUCKET_HISTORICO_PADRAO,
    )

    cliente_drive: ClienteGoogleDriveOAuth | None = None
    pasta_raiz_drive_id = os.environ.get("GOOGLE_DRIVE_PASTA_RAIZ_ID", "").strip() or None
    if args.somente_chirps:
        cliente_drive = ClienteGoogleDriveOAuth(
            client_id=_exigir_env("GOOGLE_DRIVE_CLIENT_ID"),
            client_secret=_exigir_env("GOOGLE_DRIVE_CLIENT_SECRET"),
            refresh_token=_exigir_env("GOOGLE_DRIVE_REFRESH_TOKEN"),
        )
        pasta_raiz_drive_id = _exigir_env("GOOGLE_DRIVE_PASTA_RAIZ_ID")

    cfg = ConfiguracaoExecucaoProducao(
        cliente_r2=cliente_r2,
        cliente_drive=cliente_drive,
        pasta_raiz_drive_id=pasta_raiz_drive_id,
        supabase_url=os.environ.get("SUPABASE_URL"),
        supabase_secret_key=os.environ.get("SUPABASE_SECRET_KEY"),
        url_ensemble_api=(
            os.environ.get("OPEN_METEO_ENSEMBLE_PROXY_URL", "").strip() or URL_ENSEMBLE_API_PADRAO
        ),
        token_ensemble_proxy=os.environ.get("OPEN_METEO_PROXY_TOKEN"),
        cf_access_client_id_ensemble_proxy=os.environ.get("OPEN_METEO_PROXY_CF_ACCESS_CLIENT_ID"),
        cf_access_client_secret_ensemble_proxy=os.environ.get("OPEN_METEO_PROXY_CF_ACCESS_CLIENT_SECRET"),
        gcp_weathernext_sa_json=os.environ.get("GCP_WEATHERNEXT_SA_JSON"),
        dsn_sentry=os.environ.get("SENTRY_DSN"),
        incluir_open_meteo_s3=not args.somente_chirps,
        incluir_ensemble_api=not args.somente_chirps,
        incluir_ensembles_open_data=not args.somente_chirps,
        incluir_weathernext3=not args.somente_chirps,
        incluir_dynamical_ensembles=not args.somente_chirps,
        incluir_goes19_glm=not args.somente_chirps,
        incluir_inpe_merge=not args.somente_chirps,
        incluir_imerg_late=not args.somente_chirps,
        incluir_chirps_prelim=args.somente_chirps,
    )

    resumo = asyncio.run(executar_ciclo_producao(cfg))
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    if resumo["erros"]:
        sys.exit(1)


def main() -> None:
    executar_com_guarda_sentry(
        _executar_cli,
        dsn=os.environ.get("SENTRY_DSN"),
        servico=SERVICO_SENTRY_PRODUCAO,
        contexto="cli_coletar_datalake_producao",
    )


if __name__ == "__main__":
    main()
