# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD) de `features_raios_7d.py` (contrato v2 puro de 96 features)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.raios.features_raios_7d import (
    COLUNAS_FEATURES_RAIOS_7D_V2,
    IDX_CAPE_RAIOS_V2,
    IDX_FONTES_RAIOS_V2,
    IDX_PREC_RAIOS_V2,
    eh_coluna_log1p_raios_v2,
    extrair_matriz_features_raios_v2,
    mascara_log1p_features_raios_v2,
    turno_brt_de_instante_utc,
)


def test_contrato_v2_96_features_puras_12_pilares_sem_arpege_cma_ou_doy():
    assert len(COLUNAS_FEATURES_RAIOS_7D_V2) == 96
    assert len(set(COLUNAS_FEATURES_RAIOS_7D_V2)) == 96
    assert COLUNAS_FEATURES_RAIOS_7D_V2[0] == "wn3_chuva_sum"
    assert not any("arpege" in c or "cma" in c or "doy" in c for c in COLUNAS_FEATURES_RAIOS_7D_V2)
    assert len(IDX_FONTES_RAIOS_V2) == 13  # 12 pilares + ifs025 CAPE
    assert len(IDX_CAPE_RAIOS_V2) == 5
    assert len(IDX_PREC_RAIOS_V2) == 13

    assert eh_coluna_log1p_raios_v2("ecmwf_cape_max") is True
    assert eh_coluna_log1p_raios_v2("wn3_imerg_p90_sum") is True
    assert eh_coluna_log1p_raios_v2("aifs_prob_chuva_2mm") is False
    assert eh_coluna_log1p_raios_v2("ecmwf_cin_indef_frac") is False
    assert eh_coluna_log1p_raios_v2("latitude") is False

    mascara = mascara_log1p_features_raios_v2()
    assert mascara.shape == (96,) and mascara.dtype == np.float32
    assert float(mascara.sum()) > 40.0


def test_extrair_matriz_v2_preserva_nan_e_falha_cedo_em_coluna_ausente():
    linha_ok = {c: 1.0 for c in COLUNAS_FEATURES_RAIOS_7D_V2}
    linha_sem_wn3 = dict(linha_ok)
    for i in IDX_FONTES_RAIOS_V2["wn3"]:
        linha_sem_wn3[COLUNAS_FEATURES_RAIOS_7D_V2[i]] = None  # type: ignore[assignment]

    df = pl.DataFrame([linha_ok, linha_sem_wn3])
    X = extrair_matriz_features_raios_v2(df)
    assert X.shape == (2, 96) and X.dtype == np.float32
    assert np.all(np.isfinite(X[0]))
    assert np.all(np.isnan(X[1, IDX_FONTES_RAIOS_V2["wn3"]]))
    assert np.isfinite(X[1, 90])  # contexto permanece finito

    with pytest.raises(ValueError, match="ausentes"):
        extrair_matriz_features_raios_v2(df.drop("latitude"))


def test_turno_brt_de_instante_utc_mapeia_os_4_turnos_e_rejeita_desalinhados():
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 3, 0, tzinfo=UTC)) == "madrugada_00_06"
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 9, 0, tzinfo=UTC)) == "manha_06_12"
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 15, 0, tzinfo=UTC)) == "tarde_12_18"
    assert turno_brt_de_instante_utc(datetime(2026, 12, 20, 21, 0, tzinfo=UTC)) == "noite_18_24"

    with pytest.raises(ValueError, match="alinhada"):
        turno_brt_de_instante_utc(datetime(2026, 12, 20, 12, 0, tzinfo=UTC))
    with pytest.raises(ValueError, match="UTC"):
        turno_brt_de_instante_utc(datetime(2026, 12, 20, 15, 0))
