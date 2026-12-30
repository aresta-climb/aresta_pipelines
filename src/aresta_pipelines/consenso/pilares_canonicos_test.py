# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do catálogo de 12 pilares canônicos e física de secagem."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.consenso.pilares_canonicos import (
    COLUNAS_CHUVA_6H_107,
    COLUNAS_CHUVA_24H_86,
    COLUNAS_SECAGEM_86,
    MODELOS_DESCARTADOS_CONSENSO,
    PILARES_CANONICOS_12,
    calcular_pressao_vapor_saturacao_kpa,
    calcular_radiacao_toa_3h_wm2,
    calcular_ur_e_vpd_magnus,
    extrair_matriz_features_por_contrato,
    mascara_log1p_chuva,
)


def test_catalogo_e_contratos_de_dimensoes_batem_com_os_artefatos_onnx():
    assert len(PILARES_CANONICOS_12) == 12
    assert "wn3" in PILARES_CANONICOS_12
    assert set(MODELOS_DESCARTADOS_CONSENSO) == {
        "jma_gsm",
        "cma_grapes_global",
        "meteofrance_arpege_world025",
        "cmc_gem_gdps_15km",
    }
    assert len(COLUNAS_SECAGEM_86) == 86
    assert len(COLUNAS_CHUVA_6H_107) == 107
    assert len(COLUNAS_CHUVA_24H_86) == 86
    assert len(set(COLUNAS_SECAGEM_86)) == 86
    assert len(set(COLUNAS_CHUVA_6H_107)) == 107
    assert len(set(COLUNAS_CHUVA_24H_86)) == 86

    mask_6h = mascara_log1p_chuva("6h")
    mask_24h = mascara_log1p_chuva("24h")
    assert mask_6h.shape == (107,) and mask_24h.shape == (86,)
    assert mask_6h[0] == 1.0  # wn3_imerg recebe log1p
    assert mask_6h[-1] == 0.0  # longitude não recebe log1p
    with pytest.raises(ValueError, match="Escala inválida"):
        mascara_log1p_chuva("12h")


def test_extrator_de_contrato_preserva_nan_e_falha_cedo_quando_falta_coluna():
    df = pl.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]})
    X = extrair_matriz_features_por_contrato(df, ("a", "b"))
    assert X.shape == (2, 2)
    assert X.dtype == np.float32
    assert np.isnan(X[1, 0]) and X[1, 1] == 3.0

    with pytest.raises(ValueError, match="ausentes"):
        extrair_matriz_features_por_contrato(df, ("a", "b", "c_inexistente"))


def test_fisica_magnus_ur_vpd_e_radiacao_astronomia_toa_3h():
    es_20 = calcular_pressao_vapor_saturacao_kpa(np.array([20.0]))
    assert np.isclose(es_20[0], 2.338, atol=0.01)

    ur, vpd = calcular_ur_e_vpd_magnus(np.array([25.0, 20.0]), np.array([25.0, 10.0]))
    assert np.isclose(ur[0], 100.0, atol=1e-4) and np.isclose(vpd[0], 0.0, atol=1e-4)
    assert 45.0 < ur[1] < 58.0 and vpd[1] > 1.0

    # Meio-dia solar em MG (~15:00 UTC) deve ter TOA alto (> 900 W/m²); madrugada (~03:00 UTC) = 0
    lats = np.array([-20.0, -20.0])
    lons = np.array([-44.0, -44.0])
    insts = [datetime(2026, 11, 15, 15, 0, tzinfo=UTC), datetime(2026, 11, 15, 3, 0, tzinfo=UTC)]
    toa = calcular_radiacao_toa_3h_wm2(lats, lons, insts)
    assert toa[0] > 900.0
    assert toa[1] == 0.0
