# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Contrato puro de features v2 (`96` entradas brutas, `12` pilares + `ifs025` CAPE) para raios 7d.

Alinha 100% a previsão de raios aos `12` pilares canônicos do ecossistema Aresta Climb
(removendo `ARPEGE` e `CMA` e todas as pré-agregações externas que vazavam sob `WN3 = NaN`),
preservando `NaN` autêntico para o processamento dinâmico dentro do grafo ONNX `opset 17`.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

FONTES_RAIOS_V2: dict[str, tuple[str, ...]] = {
    "wn3": (
        "wn3_chuva_sum",
        "wn3_chuva_max",
        "wn3_chuva_p50_sum",
        "wn3_chuva_p90_sum",
        "wn3_chuva_p90_max",
        "wn3_imerg_sum",
        "wn3_imerg_p90_sum",
        "wn3_temp_mean",
        "wn3_temp_max",
        "wn3_orvalho_mean",
        "wn3_depressao_min",
        "wn3_nuvens_mean",
        "wn3_nuvens_max",
        "wn3_vento_p90_max",
        "wn3_pressao_min",
    ),
    "aifs_ens": (
        "aifs_chuva_mm",
        "aifs_chuva_p90_mm",
        "aifs_chuva_spread_mm",
        "aifs_prob_chuva_2mm",
        "aifs_prob_chuva_10mm",
    ),
    "ifs_ens": (
        "ifs_ens_chuva_sum",
        "ifs_ens_chuva_p90_sum",
        "ifs_ens_prob_2mm_max",
        "ifs_ens_prob_10mm_max",
        "ifs_ens_rajada_p90_max",
    ),
    "gefs": (
        "gefs_chuva_sum",
        "gefs_chuva_p90_sum",
        "gefs_chuva_spread_sum",
        "gefs_prob_2mm_max",
        "gefs_prob_10mm_max",
        "gefs_rajada_p90_max",
    ),
    "ecmwf_ifs": (
        "ecmwf_cape_max",
        "ecmwf_cape_mean",
        "ecmwf_cin_min",
        "ecmwf_cin_mean",
        "ecmwf_cin_indef_frac",
        "ecmwf_prec_sum",
        "ecmwf_prec_max_h",
        "ecmwf_showers_sum",
        "ecmwf_showers_max_h",
    ),
    "ifs025": ("ifs025_cape_max", "ifs025_cape_mean"),
    "icon": (
        "icon_cape_max",
        "icon_cape_mean",
        "icon_cdepth_max",
        "icon_cdepth_mean",
        "icon_ctop_max",
        "icon_wc_trov_any",
        "icon_wc_trov_frac",
        "icon_wc_sev_any",
        "icon_prec_sum",
        "icon_prec_max_h",
        "icon_showers_sum",
        "icon_showers_max_h",
    ),
    "gfs": (
        "gfs_cape_max",
        "gfs_cape_mean",
        "gfs_cin_min",
        "gfs_cin_mean",
        "gfs_li_min",
        "gfs_li_mean",
        "gfs_prec_sum",
        "gfs_prec_max_h",
        "gfs_showers_sum",
        "gfs_showers_max_h",
    ),
    "ukmo": (
        "ukmo_cape_max",
        "ukmo_cape_mean",
        "ukmo_cin_min",
        "ukmo_cin_mean",
        "ukmo_prec_sum",
        "ukmo_prec_max_h",
    ),
    "aifs_single": (
        "aifs_single_prec_sum",
        "aifs_single_showers_sum",
        "aifs_single_temp_mean",
        "aifs_single_ur_mean",
        "aifs_single_nuvens_mean",
        "aifs_single_pressao_min",
    ),
    "aicon": (
        "aicon_prec_sum",
        "aicon_prec_max_h",
        "aicon_temp_mean",
        "aicon_ur_mean",
        "aicon_pressao_min",
    ),
    "aigfs": (
        "aigfs_prec_sum",
        "aigfs_temp_mean",
        "aigfs_nuvens_mean",
        "aigfs_pressao_min",
    ),
    "hgefs": (
        "hgefs_prec_sum",
        "hgefs_prec_spread",
        "hgefs_temp_mean",
        "hgefs_nuvens_mean",
        "hgefs_pressao_min",
    ),
}

FEATS_CONTEXTO_RAIOS_V2: tuple[str, ...] = (
    "sin_hora_brt",
    "cos_hora_brt",
    "hora_brt_centro",
    "latitude",
    "longitude",
    "lead_inicio_h",
)

COLUNAS_FEATURES_RAIOS_7D_V2: tuple[str, ...] = (
    tuple(c for cols in FONTES_RAIOS_V2.values() for c in cols) + FEATS_CONTEXTO_RAIOS_V2
)

_IDX_V2 = {c: i for i, c in enumerate(COLUNAS_FEATURES_RAIOS_7D_V2)}

IDX_FONTES_RAIOS_V2: dict[str, list[int]] = {
    fonte: [_IDX_V2[c] for c in cols] for fonte, cols in FONTES_RAIOS_V2.items()
}

IDX_CAPE_RAIOS_V2: tuple[int, ...] = tuple(
    _IDX_V2[c] for c in ("ecmwf_cape_max", "ifs025_cape_max", "icon_cape_max", "gfs_cape_max", "ukmo_cape_max")
)

IDX_PREC_RAIOS_V2: tuple[int, ...] = tuple(
    _IDX_V2[c]
    for c in (
        "wn3_chuva_sum",
        "wn3_imerg_sum",
        "aifs_chuva_mm",
        "ifs_ens_chuva_sum",
        "gefs_chuva_sum",
        "ecmwf_prec_sum",
        "icon_prec_sum",
        "gfs_prec_sum",
        "ukmo_prec_sum",
        "aifs_single_prec_sum",
        "aicon_prec_sum",
        "aigfs_prec_sum",
        "hgefs_prec_sum",
    )
)

_SUBSTRINGS_LOG1P: tuple[str, ...] = (
    "cape",
    "cin_min",
    "cin_mean",
    "prec",
    "showers",
    "chuva_sum",
    "chuva_max",
    "chuva_p50",
    "chuva_p90",
    "chuva_mm",
    "chuva_spread",
    "imerg",
    "cdepth",
    "ctop",
)

_MAPA_TURNO_UTC_BRT: dict[int, str] = {
    3: "madrugada_00_06",
    9: "manha_06_12",
    15: "tarde_12_18",
    21: "noite_18_24",
}


def eh_coluna_log1p_raios_v2(coluna: str) -> bool:
    """Retorna `True` se a feature tem cauda positiva longa e recebe `log1p` no grafo ONNX."""
    if "prob_" in coluna or "indef" in coluna or "frac_" in coluna:
        return False
    return any(s in coluna for s in _SUBSTRINGS_LOG1P)


def mascara_log1p_features_raios_v2() -> np.ndarray:
    """Retorna vetor binário `float32` (`96,`) indicando quais features recebem `log1p`."""
    return np.array(
        [1.0 if eh_coluna_log1p_raios_v2(c) else 0.0 for c in COLUNAS_FEATURES_RAIOS_7D_V2],
        dtype=np.float32,
    )


def turno_brt_de_instante_utc(instante_utc: datetime) -> str:
    """Mapeia início de bloco `6 h` em UTC (`03/09/15/21 UTC`) para o turno oficial em BRT."""
    if instante_utc.tzinfo is None:
        raise ValueError("Instante deve possuir fuso UTC explícito.")
    em_utc = instante_utc.astimezone(UTC)
    if em_utc.minute != 0 or em_utc.second != 0 or em_utc.hour not in _MAPA_TURNO_UTC_BRT:
        raise ValueError(
            f"Hora UTC não alinhada aos blocos 6 h BRT (03/09/15/21 UTC): {em_utc.isoformat()}"
        )
    return _MAPA_TURNO_UTC_BRT[em_utc.hour]


def extrair_matriz_features_raios_v2(df: pl.DataFrame) -> np.ndarray:
    """Extrai matriz `float32` `(N, 96)` preservando `NaN` autêntico (fail-fast se faltar coluna)."""
    ausentes = [c for c in COLUNAS_FEATURES_RAIOS_7D_V2 if c not in df.columns]
    if ausentes:
        raise ValueError(f"Colunas de features obrigatórias ausentes: {ausentes[:5]}")
    return np.column_stack(
        [
            df[c].cast(pl.Float32).fill_null(float("nan")).to_numpy().astype(np.float32, copy=False)
            for c in COLUNAS_FEATURES_RAIOS_7D_V2
        ]
    ).astype(np.float32, copy=False)
