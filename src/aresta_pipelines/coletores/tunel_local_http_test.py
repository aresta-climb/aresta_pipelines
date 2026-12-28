# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do túnel HTTP CONNECT local com sockets reais em loopback."""

from __future__ import annotations

import socket

import httpx
import pytest

from aresta_pipelines.coletores.tunel_local_http import TunelConnectLocal
from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake


def test_tunel_connect_local_encaminha_trafego_tcp_e_rejeita_metodos_invalidos():
    srv = ServidorHttpFake()
    srv.registrar("/ping", b"pong-via-tunel", "text/plain")

    with srv, TunelConnectLocal(endereco_saida="127.0.0.1") as tunel:
        assert tunel.url_proxy.startswith("http://127.0.0.1:")

        # 1. Requisição via método CONNECT real contra o ServidorHttpFake (HTTP sobre túnel)
        host, porta_s = srv.url_base.removeprefix("http://").split(":")
        with socket.create_connection(("127.0.0.1", tunel.porta), timeout=5.0) as cli:
            cli.sendall(f"CONNECT {host}:{porta_s} HTTP/1.1\r\nHost: {host}:{porta_s}\r\n\r\n".encode())
            resp_conn = cli.recv(4096)
            assert resp_conn.startswith(b"HTTP/1.1 200")
            cli.sendall(f"GET /ping HTTP/1.1\r\nHost: {host}:{porta_s}\r\nConnection: close\r\n\r\n".encode())
            corpo = b""
            while True:
                ped = cli.recv(4096)
                if not ped:
                    break
                corpo += ped
        assert b"pong-via-tunel" in corpo
        assert tunel.conexoes_estabelecidas >= 1

        # 2. Requisição HTTP direta (não-CONNECT) retorna 405 Method Not Allowed
        r_405 = httpx.get(f"{tunel.url_proxy}/direto", timeout=5.0)
        assert r_405.status_code == 405

        # 3. Conexão fechada imediatamente sem enviar cabeçalho é tratada sem derrubar o túnel
        with socket.create_connection(("127.0.0.1", tunel.porta), timeout=5.0):
            pass

        # 4. Destino inalcançável (porta 1 recusada) retorna 502 Bad Gateway
        with socket.create_connection(("127.0.0.1", tunel.porta), timeout=5.0) as cli_502:
            cli_502.sendall(b"CONNECT 127.0.0.1:1 HTTP/1.1\r\nHost: 127.0.0.1:1\r\n\r\n")
            resp_502 = cli_502.recv(4096)
        assert resp_502.startswith(b"HTTP/1.1 502")

    # Acessar url_proxy após fechar ou sem iniciar lança RuntimeError (Fail-Fast)
    tunel_fechado = TunelConnectLocal("127.0.0.1")
    with pytest.raises(RuntimeError, match="não está ativo"):
        _ = tunel_fechado.porta
