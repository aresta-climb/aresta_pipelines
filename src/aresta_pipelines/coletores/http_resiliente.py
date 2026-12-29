# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Cliente HTTP assíncrono resiliente a falhas transitórias de rede e códigos 429/5xx."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import httpx

CODIGOS_HTTP_TRANSITORIOS: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def extrair_motivo_erro_http(resp: httpx.Response) -> str:
    """Extrai o campo textual `reason` de respostas JSON de erro (ex.: Open-Meteo HTTP 429)."""
    try:
        corpo = resp.json()
    except ValueError:
        return ""
    if isinstance(corpo, dict) and isinstance(corpo.get("reason"), str):
        return corpo["reason"].strip()
    return ""


def _calcular_espera_429(resp: httpx.Response, atraso_429_s: float) -> float | None:
    """Retorna quantos segundos aguardar após HTTP 429, ou `None` para falhar rápido em cota horária/diária."""
    motivo_min = extrair_motivo_erro_http(resp).lower()
    if "daily" in motivo_min or "hourly" in motivo_min:
        return None
    retry_after = (resp.headers.get("retry-after") or "").strip()
    if retry_after:
        try:
            return max(float(retry_after), atraso_429_s)
        except ValueError:
            return atraso_429_s
    return atraso_429_s


async def requisitar_com_retry(
    cliente: httpx.AsyncClient,
    metodo: str,
    url: str,
    headers: dict[str, str] | None = None,
    tentativas: int = 5,
    atraso_retry_s: float = 0.5,
    atraso_429_s: float = 62.0,
    dormir: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> httpx.Response:
    """Executa requisição HTTP com retry exponencial em 5xx/rede e espera de janela (62 s / `Retry-After`) em 429.

    Em HTTP 429 por cota horária ou diária (`hourly`/`daily`), retorna imediatamente (Fail-Fast)
    sem desperdiçar tempo de execução aguardando reinício de janela de 1 minuto.
    """
    for tentativa in range(tentativas):
        try:
            resp = await cliente.request(metodo, url, headers=headers)
        except httpx.TransportError:
            if tentativa + 1 >= tentativas:
                raise
            await dormir(atraso_retry_s * (tentativa + 1))
            continue

        if resp.status_code == 429 and tentativa + 1 < tentativas:
            espera_429 = _calcular_espera_429(resp, atraso_429_s)
            if espera_429 is None:
                return resp
            await dormir(espera_429)
            continue

        if resp.status_code in CODIGOS_HTTP_TRANSITORIOS and tentativa + 1 < tentativas:
            await dormir(atraso_retry_s * (tentativa + 1))
            continue
        return resp
    raise RuntimeError(f"Limite de retentativas excedido em {metodo} {url}")  # pragma: no cover
