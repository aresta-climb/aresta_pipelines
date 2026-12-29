# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Controle de qualidade independente por variável nas 8 grandezas de secagem do INMET.

Cada variável não-pluviométrica (`temp_c`, `ponto_orvalho_c`, `umidade_rel_pct`, `vento_vel_ms`,
`vento_rajada_ms`, `vento_dir_graus`, `radiacao_global_wm2` e `pressao_estacao_hpa`) recebe sua
própria máscara e coluna de motivo (`<var>_qc_motivo`), impedindo que um sensor travado invalide
leituras saudáveis de outros sensores ou da precipitação da mesma estação.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

FAIXAS_FISICAS_INMET: dict[str, tuple[float, float]] = {
    "temp_c": (-15.0, 50.0),
    "ponto_orvalho_c": (-35.0, 35.0),
    "umidade_rel_pct": (0.0, 100.0),
    "vento_vel_ms": (0.0, 60.0),
    "vento_rajada_ms": (0.0, 80.0),
    "vento_dir_graus": (0.0, 360.0),
    "radiacao_global_wm2": (0.0, 1400.0),
    "pressao_estacao_hpa": (650.0, 1060.0),
}

SALTOS_HORARIOS_MAX: dict[str, float] = {
    "temp_c": 15.0,
    "ponto_orvalho_c": 15.0,
    "umidade_rel_pct": 60.0,
    "pressao_estacao_hpa": 15.0,
}

HORAS_MADRUGADA_UTC: frozenset[int] = frozenset({3, 4, 5, 6, 7})
HORAS_NOTURNAS_IMPUTACAO_UTC: frozenset[int] = frozenset({23, 0, 1, 2, 3, 4, 5, 6, 7, 8})
LIMIAR_ALTITUDE_BAROMETRICA_HPA = 30.0


def calcular_ur_magnus(temp_c: float, ponto_orvalho_c: float) -> float:
    """Calcula a umidade relativa (%) esperada pela fórmula de Magnus-Tetens."""
    a, b = 17.625, 243.04
    num = math.exp((a * ponto_orvalho_c) / (b + ponto_orvalho_c))
    den = math.exp((a * temp_c) / (b + temp_c))
    return max(0.0, min(100.0, 100.0 * (num / den)))


def calcular_pressao_padrao_hpa(altitude_m: float) -> float:
    """Retorna a pressão atmosférica padrão ICAO (hPa) para a altitude informada em metros."""
    return 1013.25 * ((1.0 - 2.25577e-5 * altitude_m) ** 5.25588)


def _marcar_flatlines(
    valores: np.ndarray,
    horas_epoch: np.ndarray,
    min_horas_padrao: int = 24,
    valor_tolerancia_48h: float | None = None,
) -> tuple[np.ndarray, list[str | None]]:
    """Detecta sequências de horas consecutivas (passo 1 h) com valor idêntico travado."""
    n = len(valores)
    motivos: list[str | None] = [None] * n
    mascara_invalida = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        v = valores[i]
        if not np.isfinite(v):
            i += 1
            continue
        j = i + 1
        while (
            j < n
            and np.isfinite(valores[j])
            and valores[j] == v
            and (horas_epoch[j] - horas_epoch[j - 1]) == 3600
        ):
            j += 1
        comprimento = j - i
        limite = 48 if (valor_tolerancia_48h is not None and v == valor_tolerancia_48h) else min_horas_padrao
        if comprimento >= limite:
            rotulo = f"flatline_{limite}h"
            mascara_invalida[i:j] = True
            for k in range(i, j):
                motivos[k] = rotulo
        i = j
    return mascara_invalida, motivos


def _aplicar_qc_estacao(df_est: pl.DataFrame) -> pl.DataFrame:
    df_ord = df_est.sort("hora_utc")
    n = df_ord.height
    horas = df_ord["hora_utc"].to_list()
    horas_epoch = np.array([int(h.timestamp()) for h in horas], dtype=np.int64)
    horas_dia = np.array([h.hour for h in horas], dtype=np.int32)

    arrays: dict[str, np.ndarray] = {}
    motivos: dict[str, list[str | None]] = {}
    for var, (vmin, vmax) in FAIXAS_FISICAS_INMET.items():
        bruto = df_ord[var].cast(pl.Float64).fill_null(float("nan")).to_numpy().copy()
        mot: list[str | None] = [None] * n
        fora = np.isfinite(bruto) & ((bruto < vmin) | (bruto > vmax))
        for idx in np.flatnonzero(fora):
            bruto[idx] = np.nan
            mot[idx] = "fora_faixa_fisica"
        arrays[var] = bruto
        motivos[var] = mot

    # 1. Consistência termodinâmica e mecânica (sem contaminar sensores sadios)
    t_arr = arrays["temp_c"]
    td_arr = arrays["ponto_orvalho_c"]
    ur_arr = arrays["umidade_rel_pct"]
    v_arr = arrays["vento_vel_ms"]
    r_arr = arrays["vento_rajada_ms"]
    rad_arr = arrays["radiacao_global_wm2"]

    for idx in range(n):
        t_val, td_val, ur_val = t_arr[idx], td_arr[idx], ur_arr[idx]
        if np.isfinite(t_val) and np.isfinite(td_val) and td_val > t_val + 0.5:
            td_arr[idx] = np.nan
            motivos["ponto_orvalho_c"][idx] = "td_maior_que_t"
            td_val = np.nan
        if np.isfinite(t_val) and np.isfinite(td_val) and np.isfinite(ur_val):
            ur_esp = calcular_ur_magnus(float(t_val), float(td_val))
            if abs(float(ur_val) - ur_esp) > 15.0:
                ur_arr[idx] = np.nan
                motivos["umidade_rel_pct"][idx] = "violacao_magnus"
        if np.isfinite(v_arr[idx]) and np.isfinite(r_arr[idx]) and r_arr[idx] < v_arr[idx] - 0.5:
            r_arr[idx] = np.nan
            motivos["vento_rajada_ms"][idx] = "rajada_menor_que_vento"
        if np.isfinite(rad_arr[idx]) and int(horas_dia[idx]) in HORAS_MADRUGADA_UTC and rad_arr[idx] > 50.0:
            rad_arr[idx] = np.nan
            motivos["radiacao_global_wm2"][idx] = "radiacao_madrugada"

    # 2. Saltos horários abruptos (Δt == 1 h)
    for var, limite_salto in SALTOS_HORARIOS_MAX.items():
        arr = arrays[var]
        mot = motivos[var]
        for idx in range(1, n):
            if (
                horas_epoch[idx] - horas_epoch[idx - 1] == 3600
                and np.isfinite(arr[idx])
                and np.isfinite(arr[idx - 1])
                and abs(float(arr[idx] - arr[idx - 1])) > limite_salto
            ):
                arr[idx] = np.nan
                mot[idx] = "salto_horario"

    # 3. Sensores travados (flatline >= 24 h; >= 48 h para UR == 100%)
    for var in FAIXAS_FISICAS_INMET:
        arr = arrays[var]
        tol_48 = 100.0 if var == "umidade_rel_pct" else None
        inv, mot_fl = _marcar_flatlines(arr, horas_epoch, min_horas_padrao=24, valor_tolerancia_48h=tol_48)
        for idx in np.flatnonzero(inv):
            arr[idx] = np.nan
            motivos[var][idx] = mot_fl[idx]

    # 4. Imputação segura de radiação noturna (23–08 UTC) somente quando há >= 4 h diurnas > 10 W/m²
    dias_utc = [h.date() for h in horas]
    horas_diurnas_por_dia: dict[object, int] = {}
    for idx in range(n):
        if np.isfinite(rad_arr[idx]) and rad_arr[idx] > 10.0:
            d = dias_utc[idx]
            horas_diurnas_por_dia[d] = horas_diurnas_por_dia.get(d, 0) + 1

    rad_secagem = rad_arr.copy()
    for idx in range(n):
        if (
            not np.isfinite(rad_secagem[idx])
            and int(horas_dia[idx]) in HORAS_NOTURNAS_IMPUTACAO_UTC
            and horas_diurnas_por_dia.get(dias_utc[idx], 0) >= 4
        ):
            rad_secagem[idx] = 0.0

    # 5. Alerta de altitude cadastral pela mediana barométrica
    p_validas = arrays["pressao_estacao_hpa"][np.isfinite(arrays["pressao_estacao_hpa"])]
    altitude_m = df_ord["altitude_m"][0]
    alerta_alt = False
    if altitude_m is not None and len(p_validas) > 0:
        desvio_p = abs(float(np.median(p_validas)) - calcular_pressao_padrao_hpa(float(altitude_m)))
        alerta_alt = desvio_p > LIMIAR_ALTITUDE_BAROMETRICA_HPA

    colunas_novas: list[pl.Series] = []
    for var in FAIXAS_FISICAS_INMET:
        vals = [None if not np.isfinite(x) else float(x) for x in arrays[var]]
        colunas_novas.append(pl.Series(var, vals, dtype=pl.Float64))
        colunas_novas.append(pl.Series(f"{var}_qc_motivo", motivos[var], dtype=pl.String))
    colunas_novas.append(
        pl.Series(
            "radiacao_secagem_wm2",
            [None if not np.isfinite(x) else float(x) for x in rad_secagem],
            dtype=pl.Float64,
        )
    )
    colunas_novas.append(pl.Series("alerta_altitude_barometrica", [alerta_alt] * n, dtype=pl.Boolean))
    return df_ord.with_columns(colunas_novas)


def aplicar_qc_secagem_inmet(horario_inmet: pl.DataFrame) -> pl.DataFrame:
    """Aplica máscaras independentes de QC nas 8 variáveis de secagem de cada estação INMET."""
    partes = [
        _aplicar_qc_estacao(grupo)
        for _, grupo in horario_inmet.group_by("codigo_inmet", maintain_order=True)
    ]
    return pl.concat(partes)
