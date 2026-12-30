# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD) de `features_raios_7d.py`."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.raios.features_raios_7d import (
    COLUNAS_BASE_ENTRADA_RAIOS_7D,
    COLUNAS_FEATURES_RAIOS_7D,
    eh_coluna_log1p,
    enriquecer_features_raios_7d,
    extrair_matriz_features_raios_7d,
    mascara_log1p_features_raios_7d,
    turno_brt_de_instante_utc,
)


def _linha_base_completa(com_ausentes_longo_prazo: bool = False) -> dict[str, float]:
    linha = {col: 1.0 for col in COLUNAS_BASE_ENTRADA_RAIOS_7D}
    linha["ecmwf_cape_max"] = 1200.0
    linha["icon_cape_max"] = 800.0
    linha["gfs_li_min"] = -4.5
    linha["cma_li_min"] = -3.0
    linha["ecmwf_prec_sum"] = 8.0
    linha["icon_prec_sum"] = 3.0
    linha["wn3_chuva_p90_sum"] = 12.0
    linha["aifs_prob_chuva_2mm"] = 0.8
    linha["ifs_ens_prob_2mm_max"] = 0.6
    linha["gefs_prob_2mm_max"] = 0.7
    if com_ausentes_longo_prazo:
        for col in (
            "ukmo_cape_max",
            "ukmo_cape_mean",
            "ukmo_cin_min",
            "ukmo_cin_mean",
            "ukmo_prec_sum",
            "ukmo_prec_max_h",
            "arpege_cape_max",
            "arpege_cape_mean",
            "arpege_prec_sum",
            "arpege_prec_max_h",
            "cma_cape_max",
            "cma_cin_min",
            "cma_li_min",
        ):
            linha[col] = float("nan")
    return linha


def test_catalogo_106_features_e_mascara_log1p_deterministica():
    assert len(COLUNAS_FEATURES_RAIOS_7D) == 106
    assert len(set(COLUNAS_FEATURES_RAIOS_7D)) == 106

    assert eh_coluna_log1p("ecmwf_cape_max") is True
    assert eh_coluna_log1p("wn3_imerg_p90_sum") is True
    assert eh_coluna_log1p("conv_log_cape_mean") is False
    assert eh_coluna_log1p("aifs_prob_chuva_2mm") is False
    assert eh_coluna_log1p("ecmwf_cin_indef_frac") is False
    assert eh_coluna_log1p("latitude") is False

    mascara = mascara_log1p_features_raios_7d()
    assert mascara.shape == (106,)
    assert mascara.dtype == np.float32
    assert float(mascara.sum()) > 50.0


def test_enriquecer_features_nan_safe_e_extracao_matriz_ordenada():
    # Linha 0: todas as fontes presentes; Linha 1: UKMO/ARPEGE/CMA ausentes (lead 135h);
    # Linha 2: todas as fontes NaN (valida proteção contra divisão por zero / warnings)
    linha_vazia = {col: float("nan") for col in COLUNAS_BASE_ENTRADA_RAIOS_7D}
    df_base = pl.DataFrame(
        [
            _linha_base_completa(com_ausentes_longo_prazo=False),
            _linha_base_completa(com_ausentes_longo_prazo=True),
            linha_vazia,
        ]
    )
    df_enr = enriquecer_features_raios_7d(df_base)
    mat = extrair_matriz_features_raios_7d(df_enr)
    assert mat.shape == (3, 106)
    assert mat.dtype == np.float32

    # Linha 1 (lead longo sem UKMO/ARPEGE/CMA) mantém consensos válidos sem propagar NaN
    assert np.isfinite(float(df_enr["conv_log_cape_mean"][1]))
    assert np.isfinite(float(df_enr["nwp_prec_mean"][1]))
    assert abs(float(df_enr["conv_li_min"][1]) - (-4.5)) < 1e-4
    assert abs(float(df_enr["ens_prob_2mm_mean"][1]) - 0.7) < 1e-4
    assert float(df_enr["conv_frac_cape_1000"][0]) > 0.0
    assert float(df_enr["nwp_frac_chuva_20"][1]) > 0.0

    # Linha 2 totalmente NaN produz NaN limpo nos consensos
    assert np.isnan(float(df_enr["conv_log_cape_mean"][2]))
    assert np.isnan(float(df_enr["nwp_frac_chuva_05"][2]))

    # Fail-Fast se faltar coluna obrigatória ao extrair matriz
    with pytest.raises(ValueError, match="ausentes"):
        extrair_matriz_features_raios_7d(df_enr.drop("latitude"))


def test_turno_brt_de_instante_utc_mapeia_os_4_turnos_e_rejeita_desalinhados():
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 3, 0, tzinfo=UTC)) == "madrugada_00_06"
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 9, 0, tzinfo=UTC)) == "manha_06_12"
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 15, 0, tzinfo=UTC)) == "tarde_12_18"
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 21, 0, tzinfo=UTC)) == "noite_18_24"

    with pytest.raises(ValueError, match="alinhada"):
        turno_brt_de_instante_utc(datetime(2026, 12, 20, 12, 0, tzinfo=UTC))
    with pytest.raises(ValueError, match="UTC"):
        turno_brt_de_instante_utc(datetime(2026, 12, 20, 15, 0))
