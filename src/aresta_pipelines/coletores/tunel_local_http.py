# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Túnel HTTP `CONNECT` local (`127.0.0.1`) com bind explícito na interface de rede de saída.

Permite rotear clientes nativos em Rust que aceitam `proxy_url` (como `icechunk.http_storage` /
`object_store`), mas não expõem `local_address`, através de uma placa de rede específica (ex.:
Wi-Fi 6 quando o Windows empata a métrica da rota padrão com uma Ethernet mais lenta).
"""

from __future__ import annotations

import selectors
import socket
import threading


def _ler_cabecalho_http(cli: socket.socket) -> bytes:
    """Lê bytes até o delimitador `\\r\\n\\r\\n` do cabeçalho da requisição."""
    cab = b""
    while b"\r\n\r\n" not in cab and len(cab) < 16_384:
        ped = cli.recv(4096)
        if not ped:
            break
        cab += ped
    return cab


def _encaminhar_bidirecional(cli: socket.socket, rem: socket.socket) -> None:
    """Encaminha fluxos TCP brutos nos dois sentidos até qualquer lado encerrar."""
    sel = selectors.DefaultSelector()
    sel.register(cli, selectors.EVENT_READ, rem)
    sel.register(rem, selectors.EVENT_READ, cli)
    try:
        while True:
            eventos = sel.select(timeout=30.0)
            for key, _ in eventos:
                src: socket.socket = key.fileobj  # type: ignore[assignment]
                dst: socket.socket = key.data
                dados = src.recv(65_536)
                if not dados:
                    return
                dst.sendall(dados)
    finally:
        sel.close()


class TunelConnectLocal:
    """Proxy HTTP `CONNECT` efêmero em `127.0.0.1:0` ligando conexões de saída a `endereco_saida`."""

    def __init__(self, endereco_saida: str) -> None:
        self._endereco_saida = endereco_saida
        self._srv: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._ativo = False
        self._lock = threading.Lock()
        self.conexoes_estabelecidas = 0

    @property
    def porta(self) -> int:
        """Retorna a porta local atribuída pelo SO enquanto o túnel estiver ativo."""
        if self._srv is None:
            raise RuntimeError("TunelConnectLocal não está ativo.")
        return int(self._srv.getsockname()[1])

    @property
    def url_proxy(self) -> str:
        """Retorna a URL `http://127.0.0.1:<porta>` pronta para `proxy_url`."""
        return f"http://127.0.0.1:{self.porta}"

    def _tratar_cliente(self, cli: socket.socket) -> None:
        rem: socket.socket | None = None
        try:
            cli.settimeout(30.0)
            cab = _ler_cabecalho_http(cli)
            if not cab:
                return
            primeira = cab.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            partes = primeira.split()
            if len(partes) < 2 or partes[0] != "CONNECT":
                cli.sendall(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
                return
            host, porta_s = partes[1].rsplit(":", 1)
            rem = socket.create_connection(
                (host, int(porta_s)),
                timeout=30.0,
                source_address=(self._endereco_saida, 0),
            )
            with self._lock:
                self.conexoes_estabelecidas += 1
            cli.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            _encaminhar_bidirecional(cli, rem)
        except OSError:
            if rem is None:
                cli.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
        finally:
            cli.close()
            if rem is not None:
                rem.close()

    def _loop_aceitar(self, srv: socket.socket) -> None:
        sel = selectors.DefaultSelector()
        sel.register(srv, selectors.EVENT_READ)
        try:
            while self._ativo:
                if not sel.select(timeout=0.01):
                    continue
                cli, _ = srv.accept()
                threading.Thread(target=self._tratar_cliente, args=(cli,), daemon=True).start()
        finally:
            sel.close()

    def __enter__(self) -> TunelConnectLocal:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(128)
        self._ativo = True
        self._srv = srv
        self._thread = threading.Thread(target=self._loop_aceitar, args=(srv,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._ativo = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._srv is not None:
            self._srv.close()
            self._srv = None
