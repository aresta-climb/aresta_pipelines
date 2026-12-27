# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais da indexação de grades nativas e leitura de `HSURF.om`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_arquivo_om_bytes,
    gerar_coordinates_om_bytes,
)
from aresta_pipelines.malha.grades_nativas import (
    GradeGaussianaO1280,
    GradeIcosaedricaIcon,
    GradeRegularWgs84,
    GradeWeatherNext0p1,
    distancia_haversine_km,
    ler_altitudes_hsurf,
)


def test_grade_regular_wgs84_mapeia_coordenadas_bordas_e_valida_erros():
    wkt = 'GEOGCRS["WGS 84", USAGE[BBOX[-90.0,-180.0,90.0,179.75]]]'
    grade = GradeRegularWgs84.a_partir_de_meta_e_shape(wkt, (721, 1440, 84))
    cel = grade.mapear(-15.7894, -47.9258)
    assert (cel.idx_y, cel.idx_x) == (297, 528)
    assert cel.distancia_km < 15.0

    # Borda global (x == nx e y == -1 / ny) faz clamp determinístico
    cel_borda = grade.mapear(-90.0, 179.99)
    assert cel_borda.idx_x == 1439 and cel_borda.idx_y == 0

    with pytest.raises(ValueError, match="BBOX não encontrado"):
        GradeRegularWgs84.a_partir_de_meta_e_shape("SEM_BBOX", (10, 10, 1))

    grade_regional = GradeRegularWgs84(ny=10, nx=10, lat_min=-25.0, lon_min=-50.0, lat_max=-15.0, lon_max=-40.0)
    with pytest.raises(ValueError, match="fora da grade"):
        grade_regional.mapear(10.0, 10.0)


def test_grade_gaussiana_o1280_cobre_hemisferios_norte_e_sul_com_precisao():
    assert GradeGaussianaO1280.TOTAL_PONTOS == 6_599_680
    assert GradeGaussianaO1280.nx_de_y(0) == 20
    assert GradeGaussianaO1280.nx_de_y(2559) == 20
    assert GradeGaussianaO1280.integral_de_y(0) == 0
    assert GradeGaussianaO1280.integral_de_y(2560) == 6_599_680

    grade = GradeGaussianaO1280()
    # Hemisfério Sul (escolhe y ou y_u conforme menor distância)
    cel_bsb = grade.mapear(-15.7894, -47.9258)
    cel_sul2 = grade.mapear(-15.84, -47.9258)
    # Hemisfério Norte positivo (lon < 180)
    cel_norte = grade.mapear(2.8, 10.0)
    assert cel_bsb.distancia_km < 8.0
    assert cel_sul2.distancia_km < 8.0
    assert cel_norte.distancia_km < 8.0
    assert cel_norte.lon_celula > 0.0


def test_grade_icosaedrica_icon_baixa_coordinates_om_e_encontra_celula_mais_proxima(tmp_path: Path):
    coords_bytes = gerar_coordinates_om_bytes([-15.8, -19.9, 50.0], [-47.9, -43.9, 10.0])
    srv = ServidorHttpFake()
    srv.registrar("/data/dwd_icon_global_native/static/coordinates.om", coords_bytes)

    with srv:
        grade = GradeIcosaedricaIcon(
            caminho_coordinates_om=tmp_path / "coords.om",
            url_base_s3=srv.url_base,
        )
        cel = grade.mapear(-19.91, -43.91)

    assert cel.celula_id == "icon_1"
    assert cel.idx_y == 0 and cel.idx_x == 1
    assert cel.distancia_km < 5.0


def test_grade_weathernext_0p1_converte_longitudes_negativas_e_positivas():
    grade = GradeWeatherNext0p1()
    cel_oeste = grade.mapear(-19.92, -43.94)
    assert (cel_oeste.idx_y, cel_oeste.idx_x) == (701, 3161)
    assert cel_oeste.celula_id == "g0.1:-19.900,-43.900"

    cel_leste = grade.mapear(0.0, 10.0)
    assert cel_leste.lon_celula == 10.0
    assert distancia_haversine_km(-20.0, -44.0, -20.0, -44.0) == 0.0


def test_ler_altitudes_hsurf_suporta_2d_1d_cache_mar_e_ausencia_404(tmp_path: Path):
    hsurf_2d = gerar_arquivo_om_bytes(
        np.array([[100.0, -999.0], [850.5, 1200.0]], dtype=np.float32),
        chunks=[2, 2],
        scale_factor=10.0,
    )
    hsurf_1d = gerar_arquivo_om_bytes(
        np.array([[1080.0, -999.0]], dtype=np.float32),
        chunks=[1, 2],
        scale_factor=10.0,
    )
    srv = ServidorHttpFake()
    srv.registrar("/data/ecmwf_ifs025/static/HSURF.om", hsurf_2d)
    srv.registrar("/data/dwd_icon_global_native/static/HSURF.om", hsurf_1d)
    srv.registrar("/data/dwd_icon/static/HSURF.om", hsurf_1d)

    with srv:
        alts_2d = ler_altitudes_hsurf(
            "ecmwf_ifs025", [0, 0, 1], [0, 1, 0], grade_1d=False, dir_grades=tmp_path, url_base_s3=srv.url_base
        )
        # Segunda leitura reutiliza o cache local
        alts_2d_cache = ler_altitudes_hsurf(
            "ecmwf_ifs025", [1], [1], grade_1d=False, dir_grades=tmp_path, url_base_s3=srv.url_base
        )
        # dwd_aicon_global_native reutiliza HSURF de dwd_icon_global_native
        alts_1d = ler_altitudes_hsurf(
            "dwd_aicon_global_native", [0, 0], [0, 1], grade_1d=True, dir_grades=tmp_path, url_base_s3=srv.url_base
        )
        # Grade 2D regular cujo HSURF estático no S3 está em formato 1D incompatível (ex.: dwd_icon)
        alts_incompativel = ler_altitudes_hsurf(
            "dwd_icon", [10], [20], grade_1d=False, dir_grades=tmp_path, url_base_s3=srv.url_base
        )
        # Modelo sem HSURF (404) retorna lista de None
        alts_404 = ler_altitudes_hsurf(
            "ncep_aigfs025", [0, 1], [0, 1], grade_1d=False, dir_grades=tmp_path, url_base_s3=srv.url_base
        )

    assert alts_2d == [100.0, None, 850.5]
    assert alts_2d_cache == [1200.0]
    assert alts_1d == [1080.0, None]
    assert alts_incompativel == [None]
    assert alts_404 == [None, None]
