# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do append POSIX `ustar`, `publicar_observacao_tardia_com_append_tar` e OAuth Drive."""

from __future__ import annotations

import json
import threading
from datetime import UTC, date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from aresta_pipelines.fakes.cliente_drive_fake import ClienteDriveFake
from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.producao.drive_tar_append import (
    ClienteGoogleDriveOAuth,
    anexar_entrada_tar_ustar,
    chave_indice_frio_r2,
    inspecionar_entradas_tar_ustar,
    publicar_observacao_tardia_com_append_tar,
)
from aresta_pipelines.producao.r2_sigv4 import calcular_sha256_hex, ler_json_r2, salvar_json_r2


def test_anexar_entrada_tar_ustar_preserva_offsets_suporta_prefixo_longo_e_valida_erros():
    # 1. Entrada curta + entrada longa (>100 B usando campo prefix do POSIX ustar)
    c1 = "v2/observacoes/pardig/ano=2026/mes=12/dia=10/pardig_20261210T0000Z.json.gz"
    d1 = b"payload-pardig-1"
    r1 = anexar_entrada_tar_ustar(None, c1, d1, mtime_segundos=1_700_000_000)
    assert not r1.ja_existia
    assert len(r1.entradas) == 1
    assert r1.bytes_tar[r1.entradas[0]["offset_dados"] : r1.entradas[0]["offset_dados"] + len(d1)] == d1

    c2 = (
        "v2/observacoes/chirps_prelim/ano=2026/mes=12/dia=10/"
        "subpasta_longa_para_exercitar_split_ustar_prefix_name/chirps_2026-12-10.parquet"
    )
    assert len(c2) > 100
    d2 = b"PAR1-chirps-conteudo"
    r2 = anexar_entrada_tar_ustar(r1.bytes_tar, c2, d2)
    assert not r2.ja_existia
    assert len(r2.entradas) == 2
    # Offset da entrada 1 permanece 100% intacto!
    assert r2.entradas[0] == r1.entradas[0]
    off2 = r2.entradas[1]["offset_dados"]
    assert r2.bytes_tar[off2 : off2 + len(d2)] == d2

    # Idempotência: anexar caminho já existente devolve o mesmo TAR sem duplicar
    r_dup = anexar_entrada_tar_ustar(r2.bytes_tar, c2, d2)
    assert r_dup.ja_existia
    assert r_dup.sha256 == r2.sha256

    # Rejeições Fail-Fast
    with pytest.raises(ValueError, match="inválido"):
        anexar_entrada_tar_ustar(None, "/absoluto/x", b"a")
    with pytest.raises(ValueError, match="inseguro"):
        anexar_entrada_tar_ustar(None, "v2/../escape", b"a")
    with pytest.raises(ValueError, match="excede limite"):
        anexar_entrada_tar_ustar(None, "a" * 120, b"a")
    with pytest.raises(ValueError, match="múltiplo positivo"):
        inspecionar_entradas_tar_ustar(b"curto")

    corrompido = bytearray(r1.bytes_tar)
    corrompido[0] ^= 0xFF
    with pytest.raises(ValueError, match="Checksum TAR inválido"):
        inspecionar_entradas_tar_ustar(bytes(corrompido))

    # TAR truncado (cabeçalho válido, mas dados cortados antes do fim)
    with pytest.raises(ValueError, match="truncada"):
        inspecionar_entradas_tar_ustar(r1.bytes_tar[:512])


def test_publicar_observacao_tardia_grava_no_r2_aberto_e_faz_append_no_tar_fechado():
    r2 = ClienteR2Fake()
    drive = ClienteDriveFake("raiz")
    agora = datetime(2026, 12, 28, 8, 0, tzinfo=UTC)

    # Caso 1: Dia aberto (2026-12-27, sem índice frio no R2) -> grava direto no R2
    dia_aberto = date(2026, 12, 27)
    chave_aberta = "v2/observacoes/chirps_prelim/ano=2026/mes=12/dia=27/chirps_2026-12-27.parquet"
    res_ab = publicar_observacao_tardia_com_append_tar(
        r2, drive, "raiz", dia_aberto, chave_aberta, b"PAR1-d27", agora=agora
    )
    assert res_ab["status"] == "publicado_r2_aberto"
    assert r2.baixar_objeto(chave_aberta) == b"PAR1-d27"

    # Caso 2: Dia fechado dentro da janela quente (2026-12-20, D-8) já com observacoes.tar no Drive
    dia_d8 = date(2026, 12, 20)
    tar_ini = anexar_entrada_tar_ustar(
        None,
        "v2/observacoes/pardig/ano=2026/mes=12/dia=20/pardig_20261220T0000Z.json.gz",
        b"pardig-bytes",
    )
    pasta_mes = drive.garantir_pasta("raiz", ["v2", "ano=2026", "mes=12"])
    meta_tar_ini = drive.enviar_ou_atualizar_arquivo(
        pasta_mes,
        "observacoes_2026-12-20.tar",
        "application/x-tar",
        tar_ini.bytes_tar,
        tar_ini.sha256,
    )
    indice_ini = {
        "versao_schema": 2,
        "data_utc": "2026-12-20",
        "gerado_em": "2026-12-22T06:00:00Z",
        "pacotes": {
            "observacoes": {
                "drive_file_id": meta_tar_ini["id"],
                "nome_arquivo": "observacoes_2026-12-20.tar",
                "tamanho_bytes": tar_ini.tamanho_bytes,
                "sha256": tar_ini.sha256,
                "entradas": tar_ini.entradas,
            }
        },
    }
    salvar_json_r2(r2, chave_indice_frio_r2(dia_d8), indice_ini)
    b_idx_ini = json.dumps(indice_ini).encode("utf-8")
    drive.enviar_ou_atualizar_arquivo(
        pasta_mes, "indice_2026-12-20.json", "application/json", b_idx_ini, calcular_sha256_hex(b_idx_ini)
    )

    # Sem credenciais Drive falha Fail-Fast
    chave_d8 = "v2/observacoes/chirps_prelim/ano=2026/mes=12/dia=20/chirps_2026-12-20.parquet"
    with pytest.raises(RuntimeError, match="Google Drive"):
        publicar_observacao_tardia_com_append_tar(r2, None, None, dia_d8, chave_d8, b"PAR1-d20", agora=agora)

    # Com Drive: faz append no TAR, atualiza índice no Drive e R2, e mantém cópia quente no R2
    res_app = publicar_observacao_tardia_com_append_tar(
        r2, drive, "raiz", dia_d8, chave_d8, b"PAR1-d20", agora=agora
    )
    assert res_app["status"] == "append_tar_drive"
    assert res_app["gravou_r2_quente"] is True
    assert r2.baixar_objeto(chave_d8) == b"PAR1-d20"

    idx_pos = ler_json_r2(r2, chave_indice_frio_r2(dia_d8))
    entradas_obs = idx_pos["pacotes"]["observacoes"]["entradas"]
    assert len(entradas_obs) == 2
    assert entradas_obs[1]["caminho"] == chave_d8

    # Segunda chamada é idempotente ("ja_indexado_drive")
    res_dup = publicar_observacao_tardia_com_append_tar(
        r2, drive, "raiz", dia_d8, chave_d8, b"PAR1-d20", agora=agora
    )
    assert res_dup["status"] == "ja_indexado_drive"

    # Caso 3: Dia já expurgado (> D-14, ex.: 2026-12-01) e sem pacote observacoes prévio -> cria novo TAR, não grava R2 quente
    dia_d27 = date(2026, 12, 1)
    salvar_json_r2(
        r2,
        chave_indice_frio_r2(dia_d27),
        {"versao_schema": 2, "data_utc": "2026-12-01", "gerado_em": "2026-12-03T06:00:00Z", "pacotes": {}},
    )
    chave_d27 = "v2/observacoes/chirps_prelim/ano=2026/mes=12/dia=01/chirps_2026-12-01.parquet"
    res_antigo = publicar_observacao_tardia_com_append_tar(
        r2, drive, "raiz", dia_d27, chave_d27, b"PAR1-d01", agora=agora
    )
    assert res_antigo["status"] == "append_tar_drive"
    assert res_antigo["gravou_r2_quente"] is False
    assert r2.baixar_objeto(chave_d27) is None


def test_cliente_google_drive_oauth_fluxo_completo_contra_http_local():
    with pytest.raises(ValueError, match="Credenciais OAuth"):
        ClienteGoogleDriveOAuth("", "sec", "rt")

    estado = {"seq": 0, "itens": {}, "sessoes": {}, "sha_override": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # pragma: no cover
            return

        def _json(self, cod: int, obj: dict, headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(cod)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            tam = int(self.headers.get("Content-Length", "0"))
            corpo = self.rfile.read(tam)
            if self.path == "/token":
                self._json(200, {"access_token": "tok_abc", "expires_in": 3600})
                return
            if self.path.startswith("/upload/files"):
                meta = json.loads(corpo.decode("utf-8"))
                estado["seq"] += 1
                sid = f"s{estado['seq']}"
                estado["sessoes"][sid] = (None, meta["name"], meta["parents"][0])
                host, porta = self.server.server_address
                self._json(200, {}, {"Location": f"http://{host}:{porta}/sessao/{sid}"})
                return
            if self.path.startswith("/api/files"):
                meta = json.loads(corpo.decode("utf-8"))
                estado["seq"] += 1
                fid = f"f{estado['seq']}"
                estado["itens"][fid] = {
                    "id": fid,
                    "name": meta["name"],
                    "mimeType": meta["mimeType"],
                    "parents": meta["parents"],
                    "dados": b"",
                }
                self._json(200, {"id": fid, "name": meta["name"]})

        def do_PATCH(self) -> None:
            tam = int(self.headers.get("Content-Length", "0"))
            meta = json.loads(self.rfile.read(tam).decode("utf-8"))
            fid = urlparse(self.path).path.split("/")[-1]
            estado["seq"] += 1
            sid = f"s{estado['seq']}"
            estado["sessoes"][sid] = (fid, meta["name"], estado["itens"][fid]["parents"][0])
            host, porta = self.server.server_address
            self._json(200, {}, {"Location": f"http://{host}:{porta}/sessao/{sid}"})

        def do_PUT(self) -> None:
            sid = self.path.split("/")[-1]
            tam = int(self.headers.get("Content-Length", "0"))
            dados = self.rfile.read(tam)
            fid_ex, nome, pai = estado["sessoes"][sid]
            if fid_ex is None:
                estado["seq"] += 1
                fid = f"f{estado['seq']}"
            else:
                fid = fid_ex
            estado["itens"][fid] = {
                "id": fid,
                "name": nome,
                "mimeType": "application/octet-stream",
                "parents": [pai],
                "dados": dados,
            }
            sha = estado["sha_override"] or calcular_sha256_hex(dados)
            self._json(200, {"id": fid, "name": nome, "size": str(len(dados)), "sha256Checksum": sha})

        def do_GET(self) -> None:
            p = urlparse(self.path)
            qs = parse_qs(p.query)
            if qs.get("alt") == ["media"]:
                fid = p.path.split("/")[-1]
                dados = estado["itens"][fid]["dados"]
                self.send_response(200)
                self.send_header("Content-Length", str(len(dados)))
                self.end_headers()
                self.wfile.write(dados)
                return
            q = qs.get("q", [""])[0]
            encontrados = []
            for it in estado["itens"].values():
                if f"'{it['parents'][0]}' in parents" in q and f"name = '{it['name']}'" in q:
                    eh_pasta = it["mimeType"] == "application/vnd.google-apps.folder"
                    if ("mimeType = " in q and eh_pasta) or ("mimeType != " in q and not eh_pasta):
                        encontrados.append(
                            {
                                "id": it["id"],
                                "name": it["name"],
                                "size": str(len(it["dados"])),
                                "sha256Checksum": calcular_sha256_hex(it["dados"]),
                            }
                        )
            self._json(200, {"files": encontrados})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        h, port = srv.server_address
        base = f"http://{h}:{port}"
        cli = ClienteGoogleDriveOAuth(
            "cid",
            "csec",
            "rtok",
            url_token_oauth=f"{base}/token",
            url_base_api=f"{base}/api",
            url_base_upload=f"{base}/upload",
        )
        pasta = cli.garantir_pasta("raiz", ["v2", "ano=2026"])
        assert cli.garantir_pasta("raiz", ["v2", "ano=2026"]) == pasta
        assert cli.buscar_arquivo_por_nome(pasta, "arq.tar") is None

        m1 = cli.enviar_ou_atualizar_arquivo(
            pasta, "arq.tar", "application/x-tar", b"v1", calcular_sha256_hex(b"v1")
        )
        assert cli.buscar_arquivo_por_nome(pasta, "arq.tar")["id"] == m1["id"]
        assert cli.baixar_arquivo(str(m1["id"])) == b"v1"

        m2 = cli.enviar_ou_atualizar_arquivo(
            pasta,
            "arq.tar",
            "application/x-tar",
            b"v2",
            calcular_sha256_hex(b"v2"),
            file_id_existente=str(m1["id"]),
        )
        assert m2["id"] == m1["id"]
        assert cli.baixar_arquivo(str(m2["id"])) == b"v2"

        estado["sha_override"] = "f" * 64
        with pytest.raises(ValueError, match="SHA-256 divergente"):
            cli.enviar_ou_atualizar_arquivo(
                pasta, "bad.tar", "application/x-tar", b"x", calcular_sha256_hex(b"x")
            )
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)
