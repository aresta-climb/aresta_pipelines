# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Engenharia de features multi-modelo (`11` fontes, `6–168 h`) e turnos BRT para previsão de raios.

Padroniza exatamente as `106` features validadas em 5-Fold espacial (`5.050.422` blocos de `6 h`
alinhados em BRT). Todas as agregações entre modelos são estritamente `NaN`-safe para tolerar o
encerramento natural de fontes de alcance menor (`UKMO > 54 h`, `ARPEGE > 102 h`, `CMA > 120 h`)
ou indisponibilidades pontuais em produção.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

FEATS_CONV_BASE: tuple[str, ...] = (
    "ecmwf_cape_max",
    "ecmwf_cape_mean",
    "ecmwf_cin_min",
    "ecmwf_cin_mean",
    "ecmwf_cin_indef_frac",
    "icon_cape_max",
    "icon_cape_mean",
    "icon_cdepth_max",
    "icon_cdepth_mean",
    "icon_ctop_max",
    "icon_wc_trov_any",
    "icon_wc_trov_frac",
    "icon_wc_sev_any",
    "arpege_cape_max",
    "arpege_cape_mean",
    "ukmo_cape_max",
    "ukmo_cape_mean",
    "ukmo_cin_min",
    "ukmo_cin_mean",
    "gfs_cape_max",
    "gfs_cape_mean",
    "gfs_cin_min",
    "gfs_cin_mean",
    "gfs_li_min",
    "gfs_li_mean",
    "ifs025_cape_max",
    "ifs025_cape_mean",
    "cma_cape_max",
    "cma_cin_min",
    "cma_li_min",
)

FEATS_CONV_DER: tuple[str, ...] = (
    "conv_log_cape_mean",
    "conv_log_cape_std",
    "conv_log_cape_max",
    "conv_li_min",
    "conv_frac_cape_500",
    "conv_frac_cape_1000",
)

FEATS_CHUVA_NWP_BASE: tuple[str, ...] = (
    "ecmwf_prec_sum",
    "ecmwf_prec_max_h",
    "ecmwf_showers_sum",
    "ecmwf_showers_max_h",
    "icon_prec_sum",
    "icon_prec_max_h",
    "icon_showers_sum",
    "icon_showers_max_h",
    "arpege_prec_sum",
    "arpege_prec_max_h",
    "gfs_prec_sum",
    "gfs_prec_max_h",
    "gfs_showers_sum",
    "gfs_showers_max_h",
    "ukmo_prec_sum",
    "ukmo_prec_max_h",
)

FEATS_CHUVA_NWP_DER: tuple[str, ...] = (
    "nwp_prec_mean",
    "nwp_prec_max",
    "nwp_prec_std",
    "nwp_showers_mean",
    "nwp_showers_max",
    "nwp_frac_chuva_05",
    "nwp_frac_chuva_20",
    "ecmwf_sqrt_cape_prec",
    "icon_sqrt_cape_prec",
    "arpege_sqrt_cape_prec",
    "gfs_sqrt_cape_prec",
)

FEATS_WN3_ENS_BASE: tuple[str, ...] = (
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
    "aifs_chuva_mm",
    "aifs_chuva_p90_mm",
    "aifs_chuva_spread_mm",
    "aifs_prob_chuva_2mm",
    "aifs_prob_chuva_10mm",
    "ifs_ens_chuva_sum",
    "ifs_ens_chuva_p90_sum",
    "ifs_ens_prob_2mm_max",
    "ifs_ens_prob_10mm_max",
    "ifs_ens_rajada_p90_max",
    "gefs_chuva_sum",
    "gefs_chuva_p90_sum",
    "gefs_chuva_spread_sum",
    "gefs_prob_2mm_max",
    "gefs_prob_10mm_max",
    "gefs_rajada_p90_max",
)

FEATS_WN3_ENS_DER: tuple[str, ...] = (
    "wn3_sqrt_arpege_cape_p90",
    "wn3_sqrt_ecmwf_cape_p90",
    "wn3_sqrt_icon_cape_p90",
    "ens_prob_2mm_mean",
    "ens_p90_max",
    "ens_chuva_mean",
)

FEATS_CONTEXTO: tuple[str, ...] = (
    "sin_hora_brt",
    "cos_hora_brt",
    "hora_brt_centro",
    "latitude",
    "longitude",
    "lead_inicio_h",
)

COLUNAS_BASE_ENTRADA_RAIOS_7D: tuple[str, ...] = (
    FEATS_CONV_BASE + FEATS_CHUVA_NWP_BASE + FEATS_WN3_ENS_BASE + FEATS_CONTEXTO
)

COLUNAS_FEATURES_RAIOS_7D: tuple[str, ...] = (
    FEATS_CONV_BASE
    + FEATS_CONV_DER
    + FEATS_CHUVA_NWP_BASE
    + FEATS_CHUVA_NWP_DER
    + FEATS_WN3_ENS_BASE
    + FEATS_WN3_ENS_DER
    + FEATS_CONTEXTO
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
    "chuva_mean",
    "imerg",
    "cdepth",
    "ctop",
    "sqrt_",
    "p90_max",
)

_MAPA_TURNO_UTC_BRT: dict[int, str] = {
    3: "madrugada_00_06",
    9: "manha_06_12",
    15: "tarde_12_18",
    21: "noite_18_24",
}


def eh_coluna_log1p(coluna: str) -> bool:
    """Retorna `True` se a feature tem cauda positiva longa e recebe `log1p` no grafo ONNX."""
    if (
        coluna.startswith("conv_log_")
        or "prob_" in coluna
        or "indef" in coluna
        or "frac_" in coluna
    ):
        return False
    return any(s in coluna for s in _SUBSTRINGS_LOG1P)


def mascara_log1p_features_raios_7d() -> np.ndarray:
    """Retorna vetor binário `float32` (`106,`) indicando quais features recebem `log1p`."""
    return np.array(
        [1.0 if eh_coluna_log1p(c) else 0.0 for c in COLUNAS_FEATURES_RAIOS_7D],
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


def _estatisticas_nan_safe(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula `(media, desvio, maximo)` linha a linha sem warnings em linhas totalmente `NaN`."""
    valido = ~np.isnan(mat)
    cont = valido.sum(axis=1)
    seguro = np.where(valido, mat, 0.0)
    media = np.where(cont > 0, seguro.sum(axis=1) / np.maximum(cont, 1), np.nan)
    diff = np.where(valido, mat - media[:, None], 0.0)
    desvio = np.where(cont > 0, np.sqrt((diff * diff).sum(axis=1) / np.maximum(cont, 1)), np.nan)
    com_neg_inf = np.where(valido, mat, -np.inf)
    maximo = np.where(cont > 0, np.max(com_neg_inf, axis=1), np.nan)
    return media.astype(np.float32), desvio.astype(np.float32), maximo.astype(np.float32)


def _fracao_acima_nan_safe(mat: np.ndarray, limiar: float) -> np.ndarray:
    valido = ~np.isnan(mat)
    cont = valido.sum(axis=1)
    acertos = (valido & (mat >= limiar)).sum(axis=1)
    return np.where(cont > 0, acertos / np.maximum(cont, 1), np.nan).astype(np.float32)


def _raiz_produto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(a, 0.0, None) * np.clip(b, 0.0, None)).astype(np.float32)


def _col_f32(df: pl.DataFrame, nome: str) -> np.ndarray:
    return df[nome].cast(pl.Float32).fill_null(float("nan")).to_numpy().astype(np.float32, copy=False)


def enriquecer_features_raios_7d(df: pl.DataFrame) -> pl.DataFrame:
    """Adiciona as `23` features derivadas multi-modelo `NaN`-safe linha a linha (zero vazamento)."""
    capes = np.column_stack(
        [
            np.clip(_col_f32(df, c), 0.0, None)
            for c in (
                "ecmwf_cape_max",
                "icon_cape_max",
                "arpege_cape_max",
                "ukmo_cape_max",
                "gfs_cape_max",
                "ifs025_cape_max",
                "cma_cape_max",
            )
        ]
    )
    m_c, s_c, mx_c = _estatisticas_nan_safe(np.log1p(capes))

    precs = np.column_stack(
        [
            np.clip(_col_f32(df, c), 0.0, None)
            for c in ("ecmwf_prec_sum", "icon_prec_sum", "arpege_prec_sum", "gfs_prec_sum", "ukmo_prec_sum")
        ]
    )
    m_p, s_p, mx_p = _estatisticas_nan_safe(precs)

    showers = np.column_stack(
        [np.clip(_col_f32(df, c), 0.0, None) for c in ("ecmwf_showers_sum", "icon_showers_sum", "gfs_showers_sum")]
    )
    m_sh, _, mx_sh = _estatisticas_nan_safe(showers)

    wn3_p90 = _col_f32(df, "wn3_chuva_p90_sum")
    probs_2mm = np.column_stack(
        [
            _col_f32(df, "aifs_prob_chuva_2mm"),
            _col_f32(df, "ifs_ens_prob_2mm_max"),
            _col_f32(df, "gefs_prob_2mm_max"),
        ]
    )
    m_pr, _, _ = _estatisticas_nan_safe(probs_2mm)

    p90s = np.column_stack(
        [
            np.clip(wn3_p90, 0.0, None),
            np.clip(_col_f32(df, "aifs_chuva_p90_mm"), 0.0, None),
            np.clip(_col_f32(df, "ifs_ens_chuva_p90_sum"), 0.0, None),
            np.clip(_col_f32(df, "gefs_chuva_p90_sum"), 0.0, None),
        ]
    )
    _, _, mx_p90 = _estatisticas_nan_safe(p90s)

    ch_ens = np.column_stack(
        [
            np.clip(_col_f32(df, "wn3_chuva_sum"), 0.0, None),
            np.clip(_col_f32(df, "aifs_chuva_mm"), 0.0, None),
            np.clip(_col_f32(df, "ifs_ens_chuva_sum"), 0.0, None),
            np.clip(_col_f32(df, "gefs_chuva_sum"), 0.0, None),
        ]
    )
    m_che, _, _ = _estatisticas_nan_safe(ch_ens)

    return df.with_columns(
        pl.Series("conv_log_cape_mean", m_c),
        pl.Series("conv_log_cape_std", s_c),
        pl.Series("conv_log_cape_max", mx_c),
        pl.Series("conv_li_min", np.fmin(_col_f32(df, "gfs_li_min"), _col_f32(df, "cma_li_min")).astype(np.float32)),
        pl.Series("conv_frac_cape_500", _fracao_acima_nan_safe(capes, 500.0)),
        pl.Series("conv_frac_cape_1000", _fracao_acima_nan_safe(capes, 1000.0)),
        pl.Series("nwp_prec_mean", m_p),
        pl.Series("nwp_prec_max", mx_p),
        pl.Series("nwp_prec_std", s_p),
        pl.Series("nwp_showers_mean", m_sh),
        pl.Series("nwp_showers_max", mx_sh),
        pl.Series("nwp_frac_chuva_05", _fracao_acima_nan_safe(precs, 0.5)),
        pl.Series("nwp_frac_chuva_20", _fracao_acima_nan_safe(precs, 2.0)),
        pl.Series("ecmwf_sqrt_cape_prec", _raiz_produto(_col_f32(df, "ecmwf_cape_max"), _col_f32(df, "ecmwf_prec_sum"))),
        pl.Series("icon_sqrt_cape_prec", _raiz_produto(_col_f32(df, "icon_cape_max"), _col_f32(df, "icon_prec_sum"))),
        pl.Series("arpege_sqrt_cape_prec", _raiz_produto(_col_f32(df, "arpege_cape_max"), _col_f32(df, "arpege_prec_sum"))),
        pl.Series("gfs_sqrt_cape_prec", _raiz_produto(_col_f32(df, "gfs_cape_max"), _col_f32(df, "gfs_prec_sum"))),
        pl.Series("wn3_sqrt_arpege_cape_p90", _raiz_produto(_col_f32(df, "arpege_cape_max"), wn3_p90)),
        pl.Series("wn3_sqrt_ecmwf_cape_p90", _raiz_produto(_col_f32(df, "ecmwf_cape_max"), wn3_p90)),
        pl.Series("wn3_sqrt_icon_cape_p90", _raiz_produto(_col_f32(df, "icon_cape_max"), wn3_p90)),
        pl.Series("ens_prob_2mm_mean", m_pr),
        pl.Series("ens_p90_max", mx_p90),
        pl.Series("ens_chuva_mean", m_che),
    )


def extrair_matriz_features_raios_7d(df: pl.DataFrame) -> np.ndarray:
    """Extrai matriz `float32` `(N, 106)` na ordem exata esperada pelo modelo ONNX."""
    ausentes = [c for c in COLUNAS_FEATURES_RAIOS_7D if c not in df.columns]
    if ausentes:
        raise ValueError(f"Colunas de features obrigatórias ausentes: {ausentes[:5]}")
    return np.column_stack([_col_f32(df, c) for c in COLUNAS_FEATURES_RAIOS_7D]).astype(np.float32, copy=False)
