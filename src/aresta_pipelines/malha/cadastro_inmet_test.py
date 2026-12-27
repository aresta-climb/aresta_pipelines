# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do cadastro de estações automáticas do INMET (`2026.zip`)."""

from __future__ import annotations

from pathlib import Path

from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake, gerar_zip_inmet_bytes
from aresta_pipelines.malha.cadastro_inmet import (
    extrair_cadastro_estacoes_inmet,
    garantir_zip_inmet,
)

_CSV_ATIVA = "\n".join(
    [
        "REGIAO:;CO",
        "UF:;DF",
        "ESTACAO:;BRASILIA",
        "CODIGO (WMO):;A001",
        "LATITUDE:;-15,789444",
        "LONGITUDE:;-47,925833",
        "ALTITUDE:;1160,96",
        "DATA DE FUNDACAO:;07/05/00",
        "Data;Hora UTC;PRECIP;P;PMAX;PMIN;RAD;T;TD;TMAX;TMIN;TDMAX;TDMIN;URMAX;URMIN;UR;VDIR;VRAJ;VVEL;",
        "2026/08/31;1200 UTC;0;;;;;22,0;;;;;;;;;;;",
        "2026/11/20;1200 UTC;0;;;;;24,5;;;;;;;;;;;",
    ]
)

_CSV_INATIVA = "\n".join(
    [
        "REGIAO:;SE",
        "UF:;MG",
        "ESTACAO:;INATIVA",
        "CODIGO (WMO):;A599",
        "LATITUDE:;-19,9",
        "LONGITUDE:;-43,9",
        "ALTITUDE:;",
        "DATA DE FUNDACAO:;01/01/10",
        "Data;Hora UTC;PRECIP;P;PMAX;PMIN;RAD;T;TD;TMAX;TMIN;TDMAX;TDMIN;URMAX;URMIN;UR;VDIR;VRAJ;VVEL;",
        "2026/10/01;0000 UTC;;;;;;;;;;;;;;;;;;",
    ]
)

_CSV_INVALIDA_E_FORA_BRASIL = "\n".join(
    [
        "REGIAO:;XX",
        "UF:;XX",
        "ESTACAO:;ANTARTICA",
        "CODIGO (WMO):;A999",
        "LATITUDE:;-62,0",
        "LONGITUDE:;-58,0",
        "ALTITUDE:;invalido",
        "DATA DE FUNDACAO:;01/01/10",
        "Data;Hora UTC;PRECIP;P;PMAX;PMIN;RAD;T;TD;TMAX;TMIN;TDMAX;TDMIN;URMAX;URMIN;UR;VDIR;VRAJ;VVEL;",
        "2026/10/01;0000 UTC;1,0;;;;;0,0;;;;;;;;;;;",
    ]
)

_CSV_SEM_CODIGO = "\n".join(
    [
        "LINHA SEM PONTO E VIRGULA",
        "UF:;MG",
        "ESTACAO:;SEM CODIGO",
        "CODIGO (WMO):;",
        "LATITUDE:;abc",
        "LONGITUDE:;-43,9",
        "ALTITUDE:;800",
        "DATA DE FUNDACAO:;01/01/10",
        "Data;Hora UTC;PRECIP;",
    ]
)


def test_garantir_zip_inmet_baixa_atomicamente_e_reusa_cache(tmp_path: Path):
    zip_bytes = gerar_zip_inmet_bytes({"A001.CSV": _CSV_ATIVA})
    srv = ServidorHttpFake()
    srv.registrar("/2026.zip", zip_bytes)
    destino = tmp_path / "2026.zip"

    with srv:
        url = f"{srv.url_base}/2026.zip"
        p1 = garantir_zip_inmet(caminho_zip=destino, url_zip=url)
        p2 = garantir_zip_inmet(caminho_zip=destino, url_zip=url)

    assert p1 == destino and p2 == destino
    assert len(srv.requisicoes) == 1


def test_extrair_cadastro_estacoes_inmet_filtra_ativas_e_descarta_invalidas(tmp_path: Path):
    zip_path = tmp_path / "2026.zip"
    zip_path.write_bytes(
        gerar_zip_inmet_bytes(
            {
                "A001.CSV": _CSV_ATIVA,
                "A599.CSV": _CSV_INATIVA,
                "A999.CSV": _CSV_INVALIDA_E_FORA_BRASIL,
                "SEM.CSV": _CSV_SEM_CODIGO,
            }
        )
    )

    df_ativas = extrair_cadastro_estacoes_inmet(caminho_zip=zip_path, apenas_ativas=True)
    assert df_ativas["ponto_id"].to_list() == ["inmet:A001"]
    assert df_ativas["ativo"][0] is True
    assert abs(df_ativas["altitude_m"][0] - 1160.96) < 1e-4

    df_todas = extrair_cadastro_estacoes_inmet(caminho_zip=zip_path, apenas_ativas=False)
    assert df_todas["ponto_id"].to_list() == ["inmet:A001", "inmet:A599"]
    assert df_todas.filter(df_todas["ponto_id"] == "inmet:A599")["ativo"][0] is False
