# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do carregamento e isolamento de pontos públicos e de calibração."""

from __future__ import annotations

import json

from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_indice_binarypb_bytes,
)
from aresta_pipelines.producao.pontos_producao import (
    PontoProducao,
    carregar_picos_publicos_http,
    carregar_pontos_calibracao_supabase,
    deduplicar_celulas_grade_regular,
)


def test_carregar_picos_e_pontos_calibracao_mantem_isolamento_de_celulas():
    srv = ServidorHttpFake()
    srv.registrar(
        "/v4/indice.binarypb",
        gerar_indice_binarypb_bytes([("cipo", "Serra do Cipó", "Santana", "MG", -19.35, -43.62)]),
    )
    srv.registrar(
        "/rest/v1/pontos_calibracao_privados?select=latitude,longitude&ativo=eq.true&limit=2000",
        json.dumps(
            [
                {"latitude": -19.36, "longitude": -43.61},  # mesma célula 0.25° do Cipó -> não duplica
                {"latitude": -22.95, "longitude": -43.21},  # célula exclusiva de calibração
                {"latitude": None, "longitude": -45.0},  # inválido -> ignorado
            ]
        ).encode("utf-8"),
        "application/json",
    )

    with srv:
        pubs = carregar_picos_publicos_http(f"{srv.url_base}/v4/indice.binarypb")
        cals = carregar_pontos_calibracao_supabase(srv.url_base, "sb_secret_chave_moderna_teste")
        assert carregar_pontos_calibracao_supabase(None, None) == []

    hdrs_supabase = [
        hdrs
        for path, hdrs in srv.cabecalhos_requisicoes
        if path.startswith("/rest/v1/pontos_calibracao_privados")
    ]
    assert len(hdrs_supabase) == 1
    assert hdrs_supabase[0].get("apikey") == "sb_secret_chave_moderna_teste"
    assert "authorization" not in hdrs_supabase[0]

    assert len(pubs) == 1
    assert len(cals) == 2

    cel_pub, cel_cal = deduplicar_celulas_grade_regular(pubs, cals, 0.25, ny=721, nx=1440)
    assert len(cel_pub) == 1
    assert len(cel_cal) == 1
    assert cel_pub[0].escopo == "publico"
    assert cel_cal[0].escopo == "calibracao"
    assert cel_pub[0].celula_id != cel_cal[0].celula_id

    # Testa também orientação norte->sul (padrão Dynamical.org)
    cel_pub_ns, _ = deduplicar_celulas_grade_regular(
        [PontoProducao("publico", -20.0, -44.0)],
        [],
        0.25,
        ny=721,
        nx=1440,
        lat_norte_para_sul=True,
    )
    assert cel_pub_ns[0].idx_y == 440  # (90 - (-20)) / 0.25
    assert cel_pub_ns[0].latitude == -20.0
