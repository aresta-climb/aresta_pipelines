# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do cadastro oficial de estações do CEMADEN (`311_24.json`)."""

from __future__ import annotations

from pathlib import Path

from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake, gerar_json_cemaden_bytes
from aresta_pipelines.malha.cadastro_cemaden import (
    carregar_estacoes_cemaden,
    garantir_cadastro_cemaden,
)


def test_carregar_estacoes_cemaden_baixa_jsonp_filtra_ativas_e_valida_coordenadas(tmp_path: Path):
    payload = gerar_json_cemaden_bytes(
        [
            {
                "idestacao": 2983,
                "codestacao": "260140901A",
                "nomeestacao": "Barreiros",
                "cidade": "BARREIROS",
                "uf": "pe",
                "latitude": -8.813,
                "longitude": -35.199,
                "acumulado": 4.73,
                "tipoestacao": "Pluviométrica",
            },
            {
                "idestacao": 2984,
                "codestacao": "230700701A",
                "nomeestacao": "Inativa",
                "cidade": "JAGUARUANA",
                "uf": "CE",
                "latitude": -4.837,
                "longitude": -37.785,
                "acumulado": None,
                "tipoestacao": "Pluviométrica",
            },
            {"idestacao": None, "latitude": -19.0, "longitude": -43.0},
            {"idestacao": 9001, "latitude": "nao_numero", "longitude": -43.0},
            {"idestacao": 9002, "latitude": 45.0, "longitude": 10.0, "acumulado": 1.0},
        ]
    )
    srv = ServidorHttpFake()
    srv.registrar("/311_24.json", payload)
    cache = tmp_path / "cemaden.json"

    with srv:
        url = f"{srv.url_base}/311_24.json"
        garantir_cadastro_cemaden(caminho_cache=cache, url_cadastro=url)
        df_ativas = carregar_estacoes_cemaden(caminho_cache=cache, apenas_ativas=True, url_cadastro=url)
        df_todas = carregar_estacoes_cemaden(caminho_cache=cache, apenas_ativas=False, url_cadastro=url)

    assert len(srv.requisicoes) == 1
    assert df_ativas["ponto_id"].to_list() == ["cemaden:2983"]
    assert df_ativas["uf"][0] == "PE"
    assert df_todas["ponto_id"].to_list() == ["cemaden:2983", "cemaden:2984"]
