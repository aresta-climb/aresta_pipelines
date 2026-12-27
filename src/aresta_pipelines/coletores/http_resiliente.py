# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Cliente HTTP assíncrono resiliente a falhas transitórias de rede e códigos 429/5xx."""

from __future__ import annotations

import asyncio

import httpx

CODIGOS_HTTP_TRANSITORIOS: frozenset[int] = frozenset({429, 500, 502, 503, 504})


async def requisitar_com_retry(
    cliente: httpx.AsyncClient,
    metodo: str,
    url: str,
    headers: dict[str, str] | None = None,
    tentativas: int = 5,
    atraso_retry_s: float = 0.5,
) -> httpx.Response:
    """Executa uma requisição HTTP com retentativas para erros de transporte e status 429/5xx.

    Falha explicitamente (Fail-Fast) assim que o limite de tentativas é esgotado.
    """
    for tentativa in range(tentativas):
        try:
            resp = await cliente.request(metodo, url, headers=headers)
        except httpx.TransportError:
            if tentativa + 1 >= tentativas:
                raise
            await asyncio.sleep(atraso_retry_s * (tentativa + 1))
            continue

        if resp.status_code in CODIGOS_HTTP_TRANSITORIOS and tentativa + 1 < tentativas:
            await asyncio.sleep(atraso_retry_s * (tentativa + 1))
            continue
        return resp
    raise RuntimeError(f"Limite de retentativas excedido em {metodo} {url}")  # pragma: no cover
