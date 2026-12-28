# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes contratuais de `ClienteDriveFake`."""

from __future__ import annotations

import pytest

from aresta_pipelines.fakes.cliente_drive_fake import ClienteDriveFake
from aresta_pipelines.producao.r2_sigv4 import calcular_sha256_hex


def test_cliente_drive_fake_pastas_upload_atualizacao_e_validacao_sha256():
    drive = ClienteDriveFake()
    p1 = drive.garantir_pasta("raiz_drive", ["v2", "ano=2026", "mes=12"])
    p2 = drive.garantir_pasta("raiz_drive", ["v2", "ano=2026", "mes=12"])
    assert p1 == p2
    assert drive.buscar_arquivo_por_nome(p1, "x.tar") is None

    dados1 = b"conteudo-v1"
    meta1 = drive.enviar_ou_atualizar_arquivo(
        p1, "x.tar", "application/x-tar", dados1, calcular_sha256_hex(dados1)
    )
    assert drive.baixar_arquivo(str(meta1["id"])) == dados1
    assert drive.buscar_arquivo_por_nome(p1, "x.tar")["id"] == meta1["id"]

    dados2 = b"conteudo-v2-atualizado"
    meta2 = drive.enviar_ou_atualizar_arquivo(
        p1,
        "x.tar",
        "application/x-tar",
        dados2,
        calcular_sha256_hex(dados2),
        file_id_existente=str(meta1["id"]),
    )
    assert meta2["id"] == meta1["id"]
    assert drive.baixar_arquivo(str(meta2["id"])) == dados2

    with pytest.raises(ValueError, match="SHA-256"):
        drive.enviar_ou_atualizar_arquivo(p1, "y.tar", "application/x-tar", b"abc", "0" * 64)
    with pytest.raises(FileNotFoundError):
        drive.baixar_arquivo("inexistente")
    with pytest.raises(FileNotFoundError):
        drive.enviar_ou_atualizar_arquivo(
            p1, "z.tar", "application/x-tar", b"a", calcular_sha256_hex(b"a"), "inexistente"
        )
