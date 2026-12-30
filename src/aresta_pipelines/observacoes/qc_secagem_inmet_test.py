# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do QC por variável nas 8 grandezas de secagem do INMET."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from aresta_pipelines.observacoes.qc_secagem_inmet import (
    aplicar_qc_secagem_inmet,
    calcular_pressao_padrao_hpa,
    calcular_ur_magnus,
)


def _grade_base(n_horas: int, codigo: str = "A501", altitude_m: float = 800.0) -> list[dict]:
    p_std = calcular_pressao_padrao_hpa(altitude_m)
    inicio = datetime(2026, 11, 10, 0, 0, tzinfo=UTC)
    linhas = []
    for h in range(n_horas):
        ts = inicio + timedelta(hours=h)
        hora_dia = ts.hour
        diurno = 10 <= hora_dia <= 20
        linhas.append(
            {
                "codigo_inmet": codigo,
                "hora_utc": ts,
                "altitude_m": altitude_m,
                "chuva_mm": 0.0,
                "temp_c": 22.0 + (h % 5) * 0.5,
                "ponto_orvalho_c": 16.0 + (h % 4) * 0.3,
                "umidade_rel_pct": calcular_ur_magnus(22.0 + (h % 5) * 0.5, 16.0 + (h % 4) * 0.3),
                "vento_vel_ms": 2.0 + (h % 3) * 0.4,
                "vento_rajada_ms": 4.0 + (h % 3) * 0.4,
                "vento_dir_graus": float((h * 25) % 360),
                "radiacao_global_wm2": 450.0 if diurno else None,
                "pressao_estacao_hpa": p_std + (h % 3) * 0.2,
            }
        )
    return linhas


def test_mascara_independente_anula_apenas_anemometro_travado_e_imputa_radiacao_noturna():
    # Dado: 30 horas onde vento_vel_ms fica travado em 0,0 m/s por 25 h, mas T, UR e chuva estão saudáveis
    linhas = _grade_base(30)
    for h in range(25):
        linhas[h]["vento_vel_ms"] = 0.0

    res = aplicar_qc_secagem_inmet(pl.DataFrame(linhas))

    # Então: vento_vel_ms é anulado nas 25 h com motivo flatline_24h, mas temp_c e chuva_mm seguem válidos
    assert res["vento_vel_ms"][:25].null_count() == 25
    assert res["vento_vel_ms_qc_motivo"][0] == "flatline_24h"
    assert res["vento_vel_ms"][25:].null_count() == 0
    assert res["temp_c"].null_count() == 0
    assert res["chuva_mm"].null_count() == 0

    # E radiação noturna ausente (23-08 UTC) recebe 0,0 W/m² em radiacao_secagem_wm2 pois houve >=4h diurnas >10 W/m²
    noturnas = res.filter(pl.col("hora_utc").dt.hour().is_in([0, 1, 2, 3, 4, 5, 6, 7, 8, 23]))
    assert noturnas["radiacao_global_wm2"].null_count() == noturnas.height
    assert (noturnas["radiacao_secagem_wm2"] == 0.0).all()


def test_regras_fisicas_termodinamicas_saltos_ur_100_e_alerta_altitude():
    # Dado: 53 horas com anomalias independentes + UR==100% travada por 49h + altitude errada (0m vs 800m)
    linhas = _grade_base(53, codigo="B835", altitude_m=0.0)
    p_800 = calcular_pressao_padrao_hpa(800.0)
    for r in linhas:
        r["pressao_estacao_hpa"] = p_800 + (r["hora_utc"].hour % 3) * 0.2

    # UR == 100% contínua por 49h (0..48, coerente com Td=T -> dispara flatline_48h)
    for h in range(49):
        linhas[h]["ponto_orvalho_c"] = linhas[h]["temp_c"]
        linhas[h]["umidade_rel_pct"] = 100.0

    # Anomalias físicas independentes em horas distintas (49..52)
    linhas[49]["ponto_orvalho_c"] = linhas[49]["temp_c"] + 2.0  # Td > T + 0,5
    linhas[50]["temp_c"] = 41.0  # salto horário brusco (+17°C em 1h)
    linhas[50]["vento_rajada_ms"] = linhas[50]["vento_vel_ms"] - 1.5  # rajada < vel - 0,5
    linhas[51]["temp_c"] = 55.0  # fora [-15, 50]
    linhas[52]["umidade_rel_pct"] = 10.0  # viola Magnus > 15 pp (T e Td válidos)
    linhas[5]["radiacao_global_wm2"] = 120.0  # 05 UTC madrugada > 50 W/m²
    linhas[14]["radiacao_global_wm2"] = 1600.0  # > 1400 W/m²

    res = aplicar_qc_secagem_inmet(pl.DataFrame(linhas))

    assert res["umidade_rel_pct"][0] is None
    assert res["umidade_rel_pct_qc_motivo"][0] == "flatline_48h"
    assert res["ponto_orvalho_c"][49] is None
    assert res["ponto_orvalho_c_qc_motivo"][49] == "td_maior_que_t"
    assert res["temp_c"][50] is None
    assert res["temp_c_qc_motivo"][50] == "salto_horario"
    assert res["vento_rajada_ms"][50] is None
    assert res["vento_rajada_ms_qc_motivo"][50] == "rajada_menor_que_vento"
    assert res["temp_c"][51] is None
    assert res["temp_c_qc_motivo"][51] == "fora_faixa_fisica"
    assert res["umidade_rel_pct"][52] is None
    assert res["umidade_rel_pct_qc_motivo"][52] == "violacao_magnus"
    assert res["radiacao_global_wm2"][5] is None
    assert res["radiacao_global_wm2_qc_motivo"][5] == "radiacao_madrugada"
    assert res["radiacao_global_wm2"][14] is None
    assert res["radiacao_global_wm2_qc_motivo"][14] == "fora_faixa_fisica"
    # Flag de altitude disparada (>30 hPa), sem anular chuva nem temperatura sadia
    assert bool(res["alerta_altitude_barometrica"][0]) is True
    assert res["chuva_mm"].null_count() == 0
    assert res["temp_c"][1] is not None


def test_piranometro_morto_o_dia_inteiro_nao_recebe_imputacao_noturna():
    linhas = _grade_base(24)
    for r in linhas:
        r["radiacao_global_wm2"] = None
    res = aplicar_qc_secagem_inmet(pl.DataFrame(linhas))
    assert res["radiacao_secagem_wm2"].null_count() == 24
    assert calcular_pressao_padrao_hpa(0.0) == pytest.approx(1013.25)
