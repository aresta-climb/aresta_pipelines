# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do cliente HTTP resiliente contra servidor TCP local real."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake


def test_requisitar_com_retry_recupera_de_503_e_queda_de_conexao_tcp():
    srv = ServidorHttpFake()
    srv.registrar("/recurso", b"ok_dados")
    # 0 simula fechamento abrupto do socket TCP; 503 simula sobrecarga transitória
    srv.programar_falhas("/recurso", [0, 503])

    async def _rodar() -> httpx.Response:
        async with httpx.AsyncClient(timeout=5.0) as cli:
            return await requisitar_com_retry(
                cli, "GET", f"{srv.url_base}/recurso", tentativas=4, atraso_retry_s=0.01
            )

    with srv:
        resp = asyncio.run(_rodar())

    assert resp.status_code == 200
    assert resp.content == b"ok_dados"
    assert len(srv.requisicoes) == 3


def test_requisitar_com_retry_propaga_erro_de_transporte_ao_esgotar_tentativas():
    srv = ServidorHttpFake()
    srv.registrar("/instavel", b"ok")
    srv.programar_falhas("/instavel", [0, 0])

    async def _rodar() -> None:
        async with httpx.AsyncClient(timeout=5.0) as cli:
            await requisitar_com_retry(
                cli, "GET", f"{srv.url_base}/instavel", tentativas=2, atraso_retry_s=0.01
            )

    with srv, pytest.raises(httpx.TransportError):
        asyncio.run(_rodar())
