# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do decodificador e baixador de `indice.binarypb`."""

from __future__ import annotations

from pathlib import Path

import pytest

from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake, gerar_indice_binarypb_bytes
from aresta_pipelines.malha.cadastro_picos import (
    carregar_picos_publicos,
    decodificar_indice_binarypb,
    normalizar_uf,
)


def test_normalizar_uf_aceita_sigla_e_nome_extenso():
    assert normalizar_uf("mg") == "MG"
    assert normalizar_uf("Minas Gerais") == "MG"
    assert normalizar_uf("Rio de Janeiro") == "RJ"
    assert normalizar_uf("Desconhecido") == "DESCONHECIDO"


def test_decodificar_indice_binarypb_extrai_picos_ordenados_e_ignora_tipos_wire_auxiliares():
    payload = gerar_indice_binarypb_bytes(
        [
            ("br_rj_capelinha", "Capelinha", "Nova Friburgo", "Rio de Janeiro", -22.228586, -42.424951),
            ("br_mg_bau", "Gruta do Baú", "Pedro Leopoldo", "Minas Gerais", -19.553453, -43.989886),
        ],
        incluir_extras_wire=True,
    )
    picos = decodificar_indice_binarypb(payload)
    assert [p.ponto_id for p in picos] == ["pico:br_mg_bau", "pico:br_rj_capelinha"]
    assert picos[0].uf == "MG"
    assert abs(picos[0].latitude - (-19.553453)) < 1e-6
    assert abs(picos[1].longitude - (-42.424951)) < 1e-6


def test_decodificar_indice_binarypb_ignora_pico_com_coordenada_incompleta():
    # Submensagem de pico (campo 2) com id="x" (campo 1) e coordenada só com latitude (campo 10 -> campo 1 = 0)
    coord_parcial = bytes([(1 << 3) | 0, 0])
    pico_parcial = bytes([(1 << 3) | 2, 1]) + b"x" + bytes([(10 << 3) | 2, len(coord_parcial)]) + coord_parcial
    raiz = bytes([(2 << 3) | 2, len(pico_parcial)]) + pico_parcial
    assert decodificar_indice_binarypb(raiz) == []


def test_decodificar_indice_binarypb_rejeita_tipo_wire_invalido():
    # Chave com tipo wire 3 (grupo obsoleto não suportado)
    with pytest.raises(ValueError, match="Tipo wire Protobuf não suportado"):
        decodificar_indice_binarypb(bytes([(1 << 3) | 3]))


def test_carregar_picos_publicos_baixa_do_servidor_e_reutiliza_cache(tmp_path: Path):
    payload = gerar_indice_binarypb_bytes(
        [("br_go_atlantida", "Atlântida", "Caldas Novas", "GO", -17.7097617, -48.4926283)]
    )
    srv = ServidorHttpFake()
    srv.registrar("/v4/indice.binarypb", payload)
    cache = tmp_path / "indice.binarypb"

    with srv:
        url = f"{srv.url_base}/v4/indice.binarypb"
        df1 = carregar_picos_publicos(caminho_cache=cache, url_indice=url)
        df2 = carregar_picos_publicos(caminho_cache=cache, url_indice=url)

    assert df1.height == 1
    assert df2.height == 1
    assert df1["uf"][0] == "GO"
    assert len(srv.requisicoes) == 1
