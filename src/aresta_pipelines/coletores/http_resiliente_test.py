# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do cliente HTTP resiliente contra servidor TCP local real."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from aresta_pipelines.coletores.http_resiliente import extrair_motivo_erro_http, requisitar_com_retry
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


def test_requisitar_com_retry_espera_janela_60s_ou_retry_after_em_429_por_minuto():
    srv = ServidorHttpFake()
    srv.registrar("/ensemble", b'{"ok":true}', "application/json")
    srv.programar_respostas(
        "/ensemble",
        [
            (429, b'{"error":true,"reason":"Minutely API request limit exceeded."}', {}),
            (429, b"texto nao json", {"Retry-After": "75"}),
            (429, b"[]", {"Retry-After": "invalido"}),
        ],
    )
    pausas: list[float] = []

    async def _dormir(seg: float) -> None:
        pausas.append(seg)

    async def _rodar() -> httpx.Response:
        async with httpx.AsyncClient(timeout=5.0) as cli:
            return await requisitar_com_retry(
                cli,
                "GET",
                f"{srv.url_base}/ensemble",
                tentativas=5,
                atraso_retry_s=0.5,
                atraso_429_s=62.0,
                dormir=_dormir,
            )

    with srv:
        resp = asyncio.run(_rodar())

    assert resp.status_code == 200
    assert pausas == [62.0, 75.0, 62.0]


def test_requisitar_com_retry_falha_rapido_em_429_de_cota_diaria_ou_horaria():
    srv = ServidorHttpFake()
    srv.programar_respostas(
        "/cota-diaria",
        [(429, b'{"error":true,"reason":"Daily API request limit exceeded. Please try again tomorrow."}', {})],
    )
    srv.programar_respostas(
        "/cota-horaria",
        [(429, b'{"error":true,"reason":"Hourly API request limit exceeded."}', {})],
    )
    pausas: list[float] = []

    async def _dormir(seg: float) -> None:
        pausas.append(seg)

    async def _rodar(caminho: str) -> httpx.Response:
        async with httpx.AsyncClient(timeout=5.0) as cli:
            return await requisitar_com_retry(
                cli,
                "GET",
                f"{srv.url_base}{caminho}",
                tentativas=5,
                atraso_429_s=62.0,
                dormir=_dormir,
            )

    with srv:
        r_dia = asyncio.run(_rodar("/cota-diaria"))
        r_hora = asyncio.run(_rodar("/cota-horaria"))

    assert r_dia.status_code == 429
    assert "Daily" in extrair_motivo_erro_http(r_dia)
    assert r_hora.status_code == 429
    assert "Hourly" in extrair_motivo_erro_http(r_hora)
    assert pausas == []
    assert len(srv.requisicoes) == 2
