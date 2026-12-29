# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Entrypoint CLI da coleta contínua (30 min) do NOAA GOES-19 ABI para o R2 v2."""

from __future__ import annotations

import asyncio
import json
import os
import sys

from aresta_pipelines.producao.coletor_goes19_abi import (
    SERVICO_SENTRY_ABI,
    ConfiguracaoColetaAbi,
    executar_ciclo_goes19_abi,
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
    cliente_r2 = ClienteR2SigV4(
        account_id=_exigir_env("R2_DINAMICO_ACCOUNT_ID"),
        access_key_id=_exigir_env("R2_DINAMICO_ACCESS_KEY_ID"),
        secret_access_key=_exigir_env("R2_DINAMICO_SECRET_ACCESS_KEY"),
        bucket=os.environ.get("R2_BUCKET_HISTORICO", "").strip() or BUCKET_HISTORICO_PADRAO,
    )
    cfg = ConfiguracaoColetaAbi(
        cliente_r2=cliente_r2,
        supabase_url=os.environ.get("SUPABASE_URL"),
        supabase_secret_key=os.environ.get("SUPABASE_SECRET_KEY"),
        dsn_sentry=os.environ.get("SENTRY_DSN"),
    )
    resumo = asyncio.run(executar_ciclo_goes19_abi(cfg))
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    if resumo["erros"]:
        sys.exit(1)


def main() -> None:
    executar_com_guarda_sentry(
        _executar_cli,
        dsn=os.environ.get("SENTRY_DSN"),
        servico=SERVICO_SENTRY_ABI,
        contexto="cli_coletar_goes19_abi_producao",
    )


if __name__ == "__main__":
    main()
