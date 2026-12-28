# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes contratuais de `ClienteR2Fake`."""

from __future__ import annotations

import pytest

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake


def test_cliente_r2_fake_armazena_lista_e_simula_falha_deterministica():
    r2 = ClienteR2Fake()
    assert r2.baixar_objeto("inexistente") is None

    r2.programar_falha_publicacao("v2/meta/x.json", vezes=1)
    with pytest.raises(RuntimeError, match="Falha simulada"):
        r2.publicar_objeto("v2/meta/x.json", b"{}")

    r2.publicar_objeto("v2/meta/x.json", b'{"ok":true}', "application/json")
    r2.publicar_objeto("v2/previsoes/a.parquet", b"PAR1")

    assert r2.baixar_objeto("v2/meta/x.json") == b'{"ok":true}'
    assert r2.listar_chaves("v2/meta/") == ["v2/meta/x.json"]
    assert len(r2.listar_chaves("v2/")) == 2
