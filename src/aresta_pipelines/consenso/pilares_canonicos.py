# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Catálogo dos 12 pilares canônicos, contratos de features ONNX e física de secagem.

Centraliza a seleção validada por ablação espaço-temporal (`12` pilares aprovados; `4` modelos
fracos descartados do consenso), os contratos exatos de colunas (`86` Secagem, `107` Chuva `6 h`,
`86` Chuva `24 h`) e as equações termodinâmicas/astronômicas (Magnus-Tetens `UR`/`VPD` e radiação
no topo da atmosfera `TOA 3 h`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

PILARES_CANONICOS_12: tuple[str, ...] = (
    "wn3",
    "aifs_ens",
    "aifs_single",
    "hgefs",
    "aigfs",
    "aicon",
    "ifs_ens",
    "gefs",
    "ifs",
    "icon",
    "gfs",
    "ukmo",
)

MODELOS_DESCARTADOS_CONSENSO: tuple[str, ...] = (
    "jma_gsm",
    "cma_grapes_global",
    "meteofrance_arpege_world025",
    "cmc_gem_gdps_15km",
)

MACROS_ORDEM_CONSENSO: tuple[str, ...] = ("Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul")

# --- Contrato Secagem 7d (86 features = 71 colunas brutas dos 12 pilares + 15 contexto) ---
COLUNAS_SECAGEM_POR_PILAR: dict[str, tuple[str, ...]] = {
    "wn3": ("wn3_t", "wn3_td", "wn3_w", "wn3_rad", "wn3_cld", "wn3_pr", "wn3_tspr"),
    "aifs025": ("aifs025_t", "aifs025_td", "aifs025_w", "aifs025_rad", "aifs025_cld", "aifs025_pr"),
    "aifs_ens": (
        "aifs_ens_t",
        "aifs_ens_td",
        "aifs_ens_w",
        "aifs_ens_rad",
        "aifs_ens_cld",
        "aifs_ens_pr",
        "aifs_ens_tspr",
    ),
    "aicon": ("aicon_t", "aicon_td", "aicon_w", "aicon_pr"),
    "icon": ("icon_t", "icon_td", "icon_w", "icon_rad", "icon_cld", "icon_pr"),
    "ifs_ens": (
        "ifs_ens_t",
        "ifs_ens_td",
        "ifs_ens_w",
        "ifs_ens_rad",
        "ifs_ens_cld",
        "ifs_ens_pr",
        "ifs_ens_tspr",
    ),
    "ifs": ("ifs_t", "ifs_td", "ifs_w", "ifs_rad", "ifs_cld", "ifs_pr"),
    "ukmo": ("ukmo_t", "ukmo_td", "ukmo_w", "ukmo_rad", "ukmo_cld", "ukmo_pr"),
    "hgefs": ("hgefs_t", "hgefs_w", "hgefs_cld", "hgefs_pr", "hgefs_tspr"),
    "aigfs": ("aigfs_t", "aigfs_w", "aigfs_cld", "aigfs_pr"),
    "gfs": ("gfs_t", "gfs_td", "gfs_w", "gfs_rad", "gfs_cld", "gfs_pr"),
    "gefs": ("gefs_t", "gefs_td", "gefs_w", "gefs_rad", "gefs_cld", "gefs_pr", "gefs_tspr"),
}

PILARES_SECAGEM_ORDEM: tuple[str, ...] = tuple(COLUNAS_SECAGEM_POR_PILAR.keys())

MAPA_DZ_POR_PILAR_SECAGEM: dict[str, str] = {
    "wn3": "dz_ifs_km",
    "ifs": "dz_ifs_km",
    "icon": "dz_icon_km",
    "aicon": "dz_icon_km",
    "ukmo": "dz_ukmo_km",
    "gfs": "dz_gfs_km",
    "aifs025": "dz_025_km",
    "aifs_ens": "dz_025_km",
    "ifs_ens": "dz_025_km",
    "hgefs": "dz_025_km",
    "aigfs": "dz_025_km",
    "gefs": "dz_025_km",
}

COLUNAS_CONTEXTO_SECAGEM: tuple[str, ...] = (
    "alt_km",
    "dz_ifs_km",
    "dz_icon_km",
    "dz_gfs_km",
    "dz_025_km",
    "dz_ukmo_km",
    "rad_toa_3h",
    "sin_h1",
    "cos_h1",
    "sin_h2",
    "cos_h2",
    "sin_doy",
    "cos_doy",
    "hor_dias",
    "lead_efetivo_h",
)

COLUNAS_SECAGEM_86: tuple[str, ...] = (
    tuple(c for p in PILARES_SECAGEM_ORDEM for c in COLUNAS_SECAGEM_POR_PILAR[p]) + COLUNAS_CONTEXTO_SECAGEM
)

_IDX_SEC = {c: i for i, c in enumerate(COLUNAS_SECAGEM_86)}
IDX_COLUNAS_SECAGEM_POR_PILAR: dict[str, list[int]] = {
    p: [_IDX_SEC[c] for c in cols] for p, cols in COLUNAS_SECAGEM_POR_PILAR.items()
}

# --- Contratos Chuva 7d (6 h = 107 features; 24 h = 86 features) ---
COLUNAS_CHUVA_6H_POR_PILAR: dict[str, tuple[str, ...]] = {
    "wn3": (
        "wn3_imerg",
        "wn3_tp",
        "wn3_tp_max1h",
        "wn3_p10",
        "wn3_p25",
        "wn3_p50",
        "wn3_p75",
        "wn3_p90",
        "wn3_imerg_max1h",
        "wn3_imerg_p50",
        "wn3_imerg_p90",
        "wn3_depressao_c",
        "wn3_nuvens_pct",
        "wn3_nuvens_bx_pct",
        "wn3_vento_kmh",
        "wn3_pressao_hpa",
        "wn3_idade_h",
        "wn3_imerg_lag1",
        "wn3_imerg_lead1",
        "wn3_tp_lag1",
        "wn3_tp_lead1",
    ),
    "aifs_ens": (
        "aifs_ens_mm",
        "aifs_ens_spread",
        "aifs_ens_p50",
        "aifs_ens_p90",
        "aifs_ens_p02",
        "aifs_ens_p2",
        "aifs_ens_p10",
        "aifs_ens_idade_h",
        "aifs_ens_mm_lag1",
        "aifs_ens_mm_lead1",
    ),
    "aifs_single": ("aifs_single_mm", "aifs_single_idade_h", "aifs_single_mm_lag1", "aifs_single_mm_lead1"),
    "hgefs": (
        "hgefs_mm",
        "hgefs_spread",
        "hgefs_nuvens_pct",
        "hgefs_pressao_hpa",
        "hgefs_mm_lag1",
        "hgefs_mm_lead1",
    ),
    "aigfs": ("aigfs_mm", "aigfs_mm_lag1", "aigfs_mm_lead1"),
    "aicon": ("aicon_mm", "aicon_mm_lag1", "aicon_mm_lead1"),
    "ifs_ens": (
        "ifs_ens_mm",
        "ifs_ens_spread",
        "ifs_ens_p50",
        "ifs_ens_p90",
        "ifs_ens_p02",
        "ifs_ens_p2",
        "ifs_ens_p10",
        "ifs_ens_mm_lag1",
        "ifs_ens_mm_lead1",
    ),
    "gefs": (
        "gefs_mm",
        "gefs_spread",
        "gefs_p90",
        "gefs_p02",
        "gefs_p2",
        "gefs_p10",
        "gefs_mm_lag1",
        "gefs_mm_lead1",
    ),
    "ifs": (
        "ifs_mm",
        "ifs_showers",
        "ifs_max_taxa",
        "ifs_temp_c",
        "ifs_depressao_c",
        "ifs_nuvens_pct",
        "ifs_nuvens_bx_pct",
        "ifs_pressao_hpa",
        "ifs_cape",
        "ifs_idade_h",
        "ifs_mm_lag1",
        "ifs_mm_lead1",
    ),
    "icon": (
        "icon_mm",
        "icon_showers",
        "icon_ur_pct",
        "icon_nuvens_pct",
        "icon_pressao_hpa",
        "icon_cape",
        "icon_idade_h",
        "icon_mm_lag1",
        "icon_mm_lead1",
    ),
    "gfs": ("gfs_mm", "gfs_showers", "gfs_ur_pct", "gfs_nuvens_pct", "gfs_idade_h", "gfs_mm_lag1", "gfs_mm_lead1"),
    "ukmo": ("ukmo_mm", "ukmo_mm_lag1", "ukmo_mm_lead1"),
}

COLUNAS_CHUVA_24H_POR_PILAR: dict[str, tuple[str, ...]] = {
    "wn3": (
        "wn3_imerg",
        "wn3_tp",
        "wn3_tp_max1h",
        "wn3_p10",
        "wn3_p25",
        "wn3_p50",
        "wn3_p75",
        "wn3_p90",
        "wn3_imerg_max1h",
        "wn3_imerg_p50",
        "wn3_imerg_p90",
        "wn3_depressao_min_c",
        "wn3_nuvens_pct",
        "wn3_nuvens_bx_pct",
        "wn3_vento_max_kmh",
        "wn3_pressao_hpa",
        "wn3_idade_h",
    ),
    "aifs_ens": (
        "aifs_ens_mm",
        "aifs_ens_spread",
        "aifs_ens_p50",
        "aifs_ens_p90",
        "aifs_ens_p02_max",
        "aifs_ens_p2_max",
        "aifs_ens_p10_max",
        "aifs_ens_p02_union",
        "aifs_ens_p2_union",
        "aifs_ens_p10_union",
        "aifs_ens_idade_h",
    ),
    "aifs_single": ("aifs_single_mm", "aifs_single_idade_h"),
    "hgefs": ("hgefs_mm", "hgefs_spread", "hgefs_nuvens_pct", "hgefs_pressao_hpa"),
    "aigfs": ("aigfs_mm",),
    "aicon": ("aicon_mm",),
    "ifs_ens": (
        "ifs_ens_mm",
        "ifs_ens_spread",
        "ifs_ens_p50",
        "ifs_ens_p90",
        "ifs_ens_p02_max",
        "ifs_ens_p2_max",
        "ifs_ens_p10_max",
        "ifs_ens_p02_union",
        "ifs_ens_p2_union",
        "ifs_ens_p10_union",
    ),
    "gefs": ("gefs_mm", "gefs_spread", "gefs_p90", "gefs_p02_max", "gefs_p2_max", "gefs_p10_max"),
    "ifs": (
        "ifs_mm",
        "ifs_showers",
        "ifs_max_taxa",
        "ifs_temp_c",
        "ifs_depressao_min_c",
        "ifs_nuvens_pct",
        "ifs_nuvens_bx_pct",
        "ifs_pressao_hpa",
        "ifs_cape",
        "ifs_idade_h",
    ),
    "icon": ("icon_mm", "icon_showers", "icon_ur_pct", "icon_nuvens_pct", "icon_pressao_hpa", "icon_cape", "icon_idade_h"),
    "gfs": ("gfs_mm", "gfs_showers", "gfs_ur_pct", "gfs_nuvens_pct", "gfs_idade_h"),
    "ukmo": ("ukmo_mm",),
}

_CTX_CHUVA_6H: tuple[str, ...] = (
    "lead_consulta_h",
    "horizonte_dias",
    "sin_hora_brt",
    "cos_hora_brt",
    "alt_km",
    *(f"macro_{m}" for m in MACROS_ORDEM_CONSENSO),
    "latitude",
    "longitude",
)

_CTX_CHUVA_24H: tuple[str, ...] = (
    "lead_consulta_h",
    "horizonte_dias",
    "n_blocos",
    "alt_km",
    *(f"macro_{m}" for m in MACROS_ORDEM_CONSENSO),
    "latitude",
    "longitude",
)

COLUNAS_CHUVA_6H_107: tuple[str, ...] = (
    tuple(c for p in PILARES_CANONICOS_12 for c in COLUNAS_CHUVA_6H_POR_PILAR[p]) + _CTX_CHUVA_6H
)

COLUNAS_CHUVA_24H_86: tuple[str, ...] = (
    tuple(c for p in PILARES_CANONICOS_12 for c in COLUNAS_CHUVA_24H_POR_PILAR[p]) + _CTX_CHUVA_24H
)

SINAIS_PRECIPITACAO_13: tuple[str, ...] = (
    "wn3_imerg",
    "wn3_tp",
    "aifs_ens_mm",
    "aifs_single_mm",
    "hgefs_mm",
    "aigfs_mm",
    "aicon_mm",
    "ifs_ens_mm",
    "gefs_mm",
    "ifs_mm",
    "icon_mm",
    "gfs_mm",
    "ukmo_mm",
)

_IDX_C6 = {c: i for i, c in enumerate(COLUNAS_CHUVA_6H_107)}
_IDX_C24 = {c: i for i, c in enumerate(COLUNAS_CHUVA_24H_86)}

IDX_COLUNAS_CHUVA_POR_PILAR: dict[str, dict[str, list[int]]] = {
    "6h": {p: [_IDX_C6[c] for c in cols] for p, cols in COLUNAS_CHUVA_6H_POR_PILAR.items()},
    "24h": {p: [_IDX_C24[c] for c in cols] for p, cols in COLUNAS_CHUVA_24H_POR_PILAR.items()},
}

_PROBS_NAO_LOG: frozenset[str] = frozenset(
    {"aifs_ens_p2", "aifs_ens_p10", "ifs_ens_p2", "ifs_ens_p10", "gefs_p2", "gefs_p10"}
)
_EXCLUSOES_LOG: tuple[str, ...] = (
    "_p02",
    "_p2_",
    "_p10_",
    "_pct",
    "pressao",
    "temp",
    "depressao",
    "vento",
    "idade",
    "lead_consulta",
    "horizonte",
    "sin_",
    "cos_",
    "lat",
    "lon",
    "alt_km",
    "macro_",
    "n_blocos",
)
_CHAVES_LOG: tuple[str, ...] = (
    "_mm",
    "wn3_tp",
    "wn3_imerg",
    "wn3_p",
    "_spread",
    "_p10",
    "_p25",
    "_p50",
    "_p75",
    "_p90",
    "_showers",
    "_max_taxa",
    "_cape",
    "_lag1",
    "_lead1",
)


def _eh_coluna_log1p_chuva(col: str) -> bool:
    if col in _PROBS_NAO_LOG or any(k in col for k in _EXCLUSOES_LOG):
        return False
    return any(k in col for k in _CHAVES_LOG)


def mascara_log1p_chuva(escala: str) -> np.ndarray:
    """Retorna vetor `float32` indicando quais colunas da escala (`6h` ou `24h`) recebem `log1p`."""
    if escala == "6h":
        colunas = COLUNAS_CHUVA_6H_107
    elif escala == "24h":
        colunas = COLUNAS_CHUVA_24H_86
    else:
        raise ValueError(f"Escala inválida para consenso de chuva: {escala!r}. Use '6h' ou '24h'.")
    return np.array([1.0 if _eh_coluna_log1p_chuva(c) else 0.0 for c in colunas], dtype=np.float32)


def extrair_matriz_features_por_contrato(df: pl.DataFrame, colunas: tuple[str, ...]) -> np.ndarray:
    """Extrai matriz `float32` na ordem exata do contrato preservando `NaN` (fail-fast se faltar coluna)."""
    ausentes = [c for c in colunas if c not in df.columns]
    if ausentes:
        raise ValueError(f"Colunas obrigatórias do contrato ONNX ausentes: {ausentes[:5]}")
    return np.column_stack(
        [df[c].cast(pl.Float32).fill_null(float("nan")).to_numpy().astype(np.float32, copy=False) for c in colunas]
    ).astype(np.float32, copy=False)


def calcular_pressao_vapor_saturacao_kpa(temp_c: np.ndarray) -> np.ndarray:
    """Calcula pressão de vapor de saturação `e_s(T)` em `kPa` pela fórmula de Magnus-Tetens."""
    t = np.asarray(temp_c, dtype=np.float64)
    return 0.6108 * np.exp((17.27 * t) / (t + 237.3))


def calcular_ur_e_vpd_magnus(
    temp_c: np.ndarray,
    ponto_orvalho_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Deriva Umidade Relativa (`%`) e Déficit de Pressão de Vapor (`VPD`, `kPa`) de `(T, Td)`."""
    t = np.asarray(temp_c, dtype=np.float64)
    td = np.minimum(np.asarray(ponto_orvalho_c, dtype=np.float64), t)
    es = calcular_pressao_vapor_saturacao_kpa(t)
    ea = calcular_pressao_vapor_saturacao_kpa(td)
    ur = np.clip(100.0 * (ea / np.maximum(es, 1e-6)), 0.0, 100.0)
    vpd = np.clip(es - ea, 0.0, None)
    return ur, vpd


def calcular_radiacao_toa_3h_wm2(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    instantes_utc: Sequence[datetime],
) -> np.ndarray:
    """Calcula a radiação solar astronômica média no topo da atmosfera (`W/m²`) no bloco `[H, H+3h)`."""
    lats_rad = np.deg2rad(np.asarray(latitudes, dtype=np.float64))
    lons_deg = np.asarray(longitudes, dtype=np.float64)
    out = np.zeros(len(instantes_utc), dtype=np.float64)

    # Integração determinística em 3 pontos médios horários (H+0.5, H+1.5, H+2.5)
    for passo_h in (0.5, 1.5, 2.5):
        for i, ts in enumerate(instantes_utc):
            t_meio = ts.astimezone(UTC) + timedelta(hours=passo_h)
            doy = t_meio.timetuple().tm_yday
            hora_utc = t_meio.hour + t_meio.minute / 60.0
            decl = math.radians(23.44) * math.sin(2.0 * math.pi * (284 + doy) / 365.0)
            hora_solar = (hora_utc + lons_deg[i] / 15.0) % 24.0
            ang_hor = math.radians(15.0 * (hora_solar - 12.0))
            cos_z = math.sin(lats_rad[i]) * math.sin(decl) + math.cos(lats_rad[i]) * math.cos(decl) * math.cos(ang_hor)
            e0 = 1.0 + 0.033 * math.cos(2.0 * math.pi * doy / 365.0)
            out[i] += max(0.0, 1361.0 * e0 * cos_z) / 3.0
    return out
