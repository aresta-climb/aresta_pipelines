# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais de `ClienteR2SigV4` e `relatar_erro_sentry` contra HTTP local real."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.producao.r2_sigv4 import (
    ClienteR2SigV4,
    calcular_sha256_hex,
    ler_json_r2,
    relatar_erro_sentry,
    salvar_json_r2,
)


class _ServidorR2ESentryLocal:
    """Micro-servidor HTTP local que registra PUT/GET/POST e cabeçalhos SigV4/Sentry."""

    def __init__(self) -> None:
        self.armazenados: dict[str, bytes] = {}
        self.cabecalhos_recebidos: list[tuple[str, str, dict[str, str]]] = []
        self.envelopes_sentry: list[bytes] = []
        self._srv: ThreadingHTTPServer | None = None
        self._th: threading.Thread | None = None

    @property
    def url_base(self) -> str:
        assert self._srv is not None
        h, p = self._srv.server_address
        return f"http://{h}:{p}"

    def __enter__(self) -> _ServidorR2ESentryLocal:
        dono = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # pragma: no cover
                return

            def do_GET(self) -> None:
                dono.cabecalhos_recebidos.append(("GET", self.path, dict(self.headers)))
                if self.path not in dono.armazenados:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                dados = dono.armazenados[self.path]
                self.send_response(200)
                self.send_header("Content-Length", str(len(dados)))
                self.end_headers()
                self.wfile.write(dados)

            def do_PUT(self) -> None:
                tam = int(self.headers.get("Content-Length", "0"))
                corpo = self.rfile.read(tam)
                dono.cabecalhos_recebidos.append(("PUT", self.path, dict(self.headers)))
                dono.armazenados[self.path] = corpo
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                tam = int(self.headers.get("Content-Length", "0"))
                corpo = self.rfile.read(tam)
                dono.cabecalhos_recebidos.append(("POST", self.path, dict(self.headers)))
                dono.envelopes_sentry.append(corpo)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._th = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *args) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
        if self._th:
            self._th.join(timeout=2.0)


def test_cliente_r2_sigv4_assina_put_get_404_e_valida_credenciais():
    with pytest.raises(ValueError, match="Credenciais R2"):
        ClienteR2SigV4("", "ak", "sk")

    relogio_fixo = lambda: datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)  # noqa: E731
    with _ServidorR2ESentryLocal() as srv:
        cli = ClienteR2SigV4(
            account_id="conta123",
            access_key_id="AK_TESTE",
            secret_access_key="SK_TESTE",
            bucket="aresta-clima-historico",
            endpoint_base=srv.url_base,
            relogio=relogio_fixo,
            atraso_retry_s=0.01,
        )
        assert cli.baixar_objeto("v2/meta/nao_existe.json") is None

        salvar_json_r2(cli, "v2/meta/estado.json", {"ok": True, "n": 7})
        lido = ler_json_r2(cli, "v2/meta/estado.json")
        assert lido == {"ok": True, "n": 7}

        # Verifica cabeçalhos SigV4 autênticos no PUT
        met, path, hdrs = srv.cabecalhos_recebidos[1]
        assert met == "PUT"
        assert path == "/aresta-clima-historico/v2/meta/estado.json"
        assert hdrs["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AK_TESTE/20261228/auto/s3/aws4_request")
        assert hdrs["x-amz-date"] == "20261228T120000Z"
        assert hdrs["x-amz-content-sha256"] == calcular_sha256_hex(srv.armazenados[path])

    # Helper JSON sobre Fake
    r2_fake = ClienteR2Fake()
    assert ler_json_r2(r2_fake, "ausente.json") is None
    salvar_json_r2(r2_fake, "a.json", {"x": 1})
    assert ler_json_r2(r2_fake, "a.json") == {"x": 1}


def test_relatar_erro_sentry_envia_envelope_valido_e_valida_dsn():
    assert relatar_erro_sentry(None, "svc", "ctx", RuntimeError("ignorado")) is False
    with pytest.raises(ValueError, match="DSN"):
        relatar_erro_sentry("not-a-dsn", "svc", "ctx", RuntimeError("x"))

    with _ServidorR2ESentryLocal() as srv:
        host_porta = srv.url_base.removeprefix("http://")
        dsn = f"http://chave_pub@{host_porta}/4512685630291968"
        try:
            raise RuntimeError("Falha simulada de teste")
        except RuntimeError as exc:
            ok = relatar_erro_sentry(
                dsn,
                servico="aresta-pipelines-30m",
                contexto="coletor_chirps",
                erro=exc,
                tags={"fonte": "chirps"},
                ambiente="producao",
                nivel="fatal",
                git_sha="abc12345",
            )
        assert ok is True
        assert len(srv.envelopes_sentry) == 1
        envelope_txt = srv.envelopes_sentry[0].decode("utf-8")
        assert "Falha simulada de teste" in envelope_txt
        assert '"environment": "producao"' in envelope_txt
        assert '"level": "fatal"' in envelope_txt
        assert '"service": "aresta_pipelines"' in envelope_txt
        assert '"git_sha": "abc12345"' in envelope_txt
        assert '"frames"' in envelope_txt
        assert srv.cabecalhos_recebidos[0][1] == "/api/4512685630291968/envelope/"


def test_executar_com_guarda_sentry_reporta_excecao_fatal_e_propaga(monkeypatch):
    from aresta_pipelines.producao.r2_sigv4 import (
        executar_com_guarda_sentry,
        resolver_ambiente_sentry,
    )

    monkeypatch.delenv("SENTRY_ENVIRONMENT", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert resolver_ambiente_sentry() == "producao"
    monkeypatch.setenv("GITHUB_ACTIONS", "false")
    assert resolver_ambiente_sentry() == "dev"
    monkeypatch.setenv("SENTRY_ENVIRONMENT", "beta")
    assert resolver_ambiente_sentry() == "beta"

    assert executar_com_guarda_sentry(lambda: 42, None, "cli", "ok") == 42

    with _ServidorR2ESentryLocal() as srv:
        host_porta = srv.url_base.removeprefix("http://")
        dsn = f"http://chave_pub@{host_porta}/4512685630291968"
        monkeypatch.setenv("GITHUB_SHA", "deadbeef1234")
        monkeypatch.setenv("SENTRY_ENVIRONMENT", "producao")

        def _falhar() -> None:
            raise ValueError("Variavel critica ausente")

        with pytest.raises(ValueError, match="Variavel critica ausente"):
            executar_com_guarda_sentry(_falhar, dsn, "aresta-pipelines-cli", "startup")

        assert len(srv.envelopes_sentry) == 1
        corpo = srv.envelopes_sentry[0].decode("utf-8")
        assert '"level": "fatal"' in corpo
        assert '"git_sha": "deadbeef1234"' in corpo
        assert "Variavel critica ausente" in corpo

        # SystemExit (ex.: sys.exit(1) após erros isolados já reportados) propaga sem enviar falso fatal ao Sentry
        def _sair_codigo_1() -> None:
            raise SystemExit(1)

        with pytest.raises(SystemExit) as exc_info:
            executar_com_guarda_sentry(_sair_codigo_1, dsn, "aresta-pipelines-cli", "exit_controlado")
        assert exc_info.value.code == 1
        assert len(srv.envelopes_sentry) == 1
