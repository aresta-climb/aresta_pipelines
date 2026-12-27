# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes unitários para indexação de grades nativas, agrupamento de faixas e decodificadores."""

from __future__ import annotations

from aresta_pipelines.coletores.open_meteo_s3 import agrupar_faixas_por_chunk
from aresta_pipelines.malha.grades_nativas import (
    GradeGaussianaO1280,
    GradeRegularWgs84,
    GradeWeatherNext0p1,
    distancia_haversine_km,
)


def test_grade_regular_wgs84_mapeia_brasilia_exatamente():
    wkt = 'GEOGCRS["WGS 84", USAGE[BBOX[-90.0,-180.0,90.0,179.75]]]'
    grade = GradeRegularWgs84.a_partir_de_meta_e_shape(wkt, (721, 1440, 84))
    cel = grade.mapear(-15.7894, -47.9258)
    assert cel.idx_y == 297
    assert cel.idx_x == 528
    assert abs(cel.lat_celula - (-15.75)) < 1e-4
    assert abs(cel.lon_celula - (-48.0)) < 1e-4
    assert cel.distancia_km < 15.0


def test_grade_gaussiana_o1280_total_pontos_e_simetria():
    assert GradeGaussianaO1280.TOTAL_PONTOS == 6_599_680
    assert GradeGaussianaO1280.nx_de_y(0) == 20
    assert GradeGaussianaO1280.nx_de_y(2559) == 20
    assert GradeGaussianaO1280.integral_de_y(0) == 0
    assert GradeGaussianaO1280.integral_de_y(2560) == 6_599_680

    grade = GradeGaussianaO1280()
    cel = grade.mapear(-15.7894, -47.9258)
    assert 0 <= cel.idx_x < GradeGaussianaO1280.TOTAL_PONTOS
    assert cel.distancia_km < 8.0


def test_grade_weathernext_0p1_converte_lon_negativa_para_0_360():
    grade = GradeWeatherNext0p1()
    cel = grade.mapear(-19.92, -43.94)
    assert cel.idx_y == 701  # (-19.9 + 90) * 10
    assert cel.idx_x == 3161  # (360 - 43.9) * 10
    assert cel.celula_id == "g0.1:-19.900,-43.900"
    assert cel.distancia_km < 8.0


def test_agrupar_faixas_por_chunk_mescla_lacunas_pequenas_e_separa_grandes():
    # chunk_x = 10, gap_max_chunks = 2 -> chunks 0, 1, 3 ficam juntos; chunk 10 separa
    faixas = agrupar_faixas_por_chunk([32, 2, 14, 105, 108], chunk_x=10, gap_max_chunks=2)
    assert len(faixas) == 2
    assert faixas[0][0] == 2 and faixas[0][1] == 32
    assert faixas[1][0] == 105 and faixas[1][1] == 108


def test_distancia_haversine_zero_no_mesmo_ponto():
    assert distancia_haversine_km(-20.0, -44.0, -20.0, -44.0) == 0.0
