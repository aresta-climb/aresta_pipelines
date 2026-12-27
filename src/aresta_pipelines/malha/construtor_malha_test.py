# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes de integração do construtor unificado da malha espacial do Recorte A."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.configuracao import DefinicaoModeloOpenMeteo
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_arquivo_om_bytes,
    gerar_coordinates_om_bytes,
    gerar_indice_binarypb_bytes,
    gerar_json_cemaden_bytes,
    gerar_xml_list_bucket_s3,
    gerar_zip_inmet_bytes,
)
from aresta_pipelines.malha.construtor_malha import (
    classificar_regiao_escalada,
    construir_malha_recorte_a,
)


def test_classificar_regiao_escalada_cobre_todos_os_biomas_brasileiros():
    assert classificar_regiao_escalada("MG", -19.9, -43.9) == "MG Central"
    assert classificar_regiao_escalada("MG", -22.5, -45.5) == "MG Outros / Mantiqueira"
    assert classificar_regiao_escalada("RJ", -22.5, -43.2) == "Serra do Mar SP/RJ"
    assert classificar_regiao_escalada("ES", -20.3, -40.3) == "Sudeste Litoral/Interior"
    assert classificar_regiao_escalada("RS", -29.3, -50.8) == "Sul"
    assert classificar_regiao_escalada("BA", -12.5, -41.4) == "Chapada Diamantina/BA"
    assert classificar_regiao_escalada("PE", -8.0, -35.0) == "Nordeste"
    assert classificar_regiao_escalada("GO", -16.6, -49.2) == "Centro-Oeste"
    assert classificar_regiao_escalada("AM", -3.1, -60.0) == "Norte"
    assert classificar_regiao_escalada("XX", 0.0, 0.0) == "Outros"


def test_construir_malha_recorte_a_integra_picos_inmet_cemaden_e_tres_tipos_de_grade(tmp_path: Path):
    srv = ServidorHttpFake()
    srv.registrar(
        "/indice.binarypb",
        gerar_indice_binarypb_bytes([("br_mg_bau", "Baú", "Pedro Leopoldo", "Minas Gerais", -19.55, -43.99)]),
    )
    csv_inmet = "\n".join(
        [
            "REGIAO:;CO", "UF:;DF", "ESTACAO:;BRASILIA", "CODIGO (WMO):;A001",
            "LATITUDE:;-15,79", "LONGITUDE:;-47,93", "ALTITUDE:;1161,0", "DATA DE FUNDACAO:;01/01/00",
            "Data;Hora UTC;PRECIP;P;PMAX;PMIN;RAD;T;TD;TMAX;TMIN;TDMAX;TDMIN;URMAX;URMIN;UR;VDIR;VRAJ;VVEL;",
            "2026/11/20;1200 UTC;0;;;;;25,0;;;;;;;;;;;",
        ]
    )
    srv.registrar("/2026.zip", gerar_zip_inmet_bytes({"A001.CSV": csv_inmet}))
    srv.registrar(
        "/311_24.json",
        gerar_json_cemaden_bytes(
            [
                {
                    "idestacao": 100, "codestacao": "C1", "nomeestacao": "Ativa", "cidade": "BH",
                    "uf": "MG", "latitude": -19.9, "longitude": -43.9, "acumulado": 0.0, "tipoestacao": "Pluviométrica",
                },
                {
                    "idestacao": 101, "codestacao": "C2", "nomeestacao": "Inativa", "cidade": "BH",
                    "uf": "MG", "latitude": -19.8, "longitude": -43.8, "acumulado": None, "tipoestacao": "Pluviométrica",
                },
            ]
        ),
    )

    # Fixtures Open-Meteo: regular (ecmwf_ifs025), O1280 (ecmwf_ifs), icosaédrica (dwd_icon_global_native)
    srv.registrar(
        "/?list-type=2&prefix=data_run/ecmwf_ifs025/2026/12/20/&delimiter=/",
        gerar_xml_list_bucket_s3(["data_run/ecmwf_ifs025/2026/12/20/0000Z/"]),
    )
    meta_reg = {"crs_wkt": 'GEOGCRS["WGS 84", USAGE[BBOX[-90.0,-180.0,90.0,179.75]]]'}
    srv.registrar("/data_run/ecmwf_ifs025/2026/12/20/0000Z/meta.json", json.dumps(meta_reg).encode())
    srv.registrar(
        "/data_run/ecmwf_ifs025/2026/12/20/0000Z/precipitation.om",
        gerar_arquivo_om_bytes(np.zeros((721, 1440, 2), dtype=np.float32), chunks=[1, 360, 2]),
    )
    srv.registrar(
        "/data/dwd_icon_global_native/static/coordinates.om",
        gerar_coordinates_om_bytes([-15.8, -19.55, -19.9], [-47.93, -43.99, -43.9]),
    )

    modelos = (
        DefinicaoModeloOpenMeteo("ecmwf_ifs025", "regular_wgs84", ("precipitation",), date(2026, 9, 24)),
        DefinicaoModeloOpenMeteo("ecmwf_ifs", "ecmwf_o1280", ("precipitation",), date(2026, 9, 24)),
        DefinicaoModeloOpenMeteo("dwd_icon_global_native", "icon_icosaedrica", ("precipitation",), date(2026, 10, 3)),
        DefinicaoModeloOpenMeteo("dwd_aicon_global_native", "icon_icosaedrica", ("precipitation",), date(2026, 10, 20)),
    )

    with srv:
        res = construir_malha_recorte_a(
            apenas_estacoes_ativas=True,
            modelos=modelos,
            dir_malha=tmp_path / "malha",
            dir_grades=tmp_path / "grades",
            caminho_indice_picos=tmp_path / "indice.binarypb",
            caminho_zip_inmet=tmp_path / "2026.zip",
            caminho_cadastro_cemaden=tmp_path / "cemaden.json",
            url_indice_picos=f"{srv.url_base}/indice.binarypb",
            url_zip_inmet=f"{srv.url_base}/2026.zip",
            url_cadastro_cemaden=f"{srv.url_base}/311_24.json",
            url_base_s3=srv.url_base,
        )

    assert res["total_pontos"] == 3
    assert res["total_picos"] == 1
    assert res["total_inmet"] == 1
    assert res["total_cemaden"] == 1
    assert set(res["celulas_por_modelo"].keys()) == {
        "weathernext_3",
        "ecmwf_ifs025",
        "ecmwf_ifs",
        "dwd_icon_global_native",
        "dwd_aicon_global_native",
    }
    assert pl.read_parquet(tmp_path / "malha" / "ponte_ponto_celula.parquet").height == 3 * 5
    assert pl.read_parquet(tmp_path / "malha" / "cadastro_cemaden_completo.parquet").height == 2


def test_construir_malha_falha_explicitamente_quando_modelo_regular_sem_rodadas(tmp_path: Path):
    srv = ServidorHttpFake()
    srv.registrar("/indice.binarypb", gerar_indice_binarypb_bytes([("p1", "P", "BH", "MG", -19.9, -43.9)]))
    srv.registrar("/2026.zip", gerar_zip_inmet_bytes({}))
    srv.registrar("/311_24.json", gerar_json_cemaden_bytes([]))
    srv.registrar(
        "/?list-type=2&prefix=data_run/dwd_icon/2026/11/20/&delimiter=/",
        gerar_xml_list_bucket_s3([]),
    )

    modelos = (DefinicaoModeloOpenMeteo("dwd_icon", "regular_wgs84", ("precipitation",), date(2026, 9, 25)),)
    with srv, pytest.raises(RuntimeError, match="Nenhuma rodada encontrada"):
        construir_malha_recorte_a(
            modelos=modelos,
            dir_malha=tmp_path / "malha",
            dir_grades=tmp_path / "grades",
            caminho_indice_picos=tmp_path / "indice.binarypb",
            caminho_zip_inmet=tmp_path / "2026.zip",
            caminho_cadastro_cemaden=tmp_path / "cemaden.json",
            url_indice_picos=f"{srv.url_base}/indice.binarypb",
            url_zip_inmet=f"{srv.url_base}/2026.zip",
            url_cadastro_cemaden=f"{srv.url_base}/311_24.json",
            url_base_s3=srv.url_base,
        )
