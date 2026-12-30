# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do combinado_hibrido_v1 (Residual Kriging/IDW + leave-station-out)."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest

from aresta_pipelines.observacoes.combinado_hibrido import construir_combinado_hibrido_v1


def test_combinado_hibrido_corrige_perto_encolhe_acima_de_10km_e_respeita_leave_station_out():
    ts = datetime(2026, 11, 10, 12, 0, tzinfo=UTC)
    # Dado: 2 picos alvo (1 a ~1,1 km do pluviômetro limpo; 1 isolado a ~45 km) + 1 própria estação
    alvos = pl.DataFrame(
        {
            "alvo_id": ["pico:proximo", "pico:isolado", "cemaden:V1"],
            "latitude": [-20.01, -20.40, -20.00],
            "longitude": [-44.00, -44.00, -44.00],
            "instante_utc": [ts, ts, ts],
            "chuva_areal_mm": [10.0, 10.0, 10.0],
            "prob_areal_0p2mm": [0.80, 0.80, 0.80],
            "prob_areal_2mm": [0.60, 0.60, 0.60],
            "prob_areal_10mm": [0.30, 0.30, 0.30],
        }
    )
    # Vizinho limpo em (-20.00, -44.00) mediu 20,0 mm (resíduo +10,0 mm)
    vizinhos = pl.DataFrame(
        {
            "estacao_id": ["cemaden:V1"],
            "latitude": [-20.00],
            "longitude": [-44.00],
            "instante_utc": [ts],
            "chuva_obs_mm": [20.0],
            "chuva_areal_mm": [10.0],
            "prob_areal_0p2mm": [0.80],
            "prob_areal_2mm": [0.60],
            "prob_areal_10mm": [0.30],
        }
    )

    res = construir_combinado_hibrido_v1(alvos, vizinhos, excluir_propria_estacao=True)
    por_id = {r["alvo_id"]: r for r in res.to_dicts()}

    # 1. Pico a ~1,1 km recebe correção substancial respeitando o nugget de 53% (máx ~38% do resíduo +10)
    prox = por_id["pico:proximo"]
    assert 13.0 < prox["chuva_mm"] < 14.5
    assert prox["prob_chuva_0p2mm"] >= prox["prob_chuva_2mm"] >= prox["prob_chuva_10mm"]
    assert prox["prob_chuva_10mm"] > 0.30
    assert prox["dist_vizinho_mais_proximo_km"] == pytest.approx(1.11, rel=0.05)

    # 2. Pico isolado (>30 km) devolve exatamente o combinado_areal_0p10_v1 sem degradação
    iso = por_id["pico:isolado"]
    assert iso["chuva_mm"] == pytest.approx(10.0)
    assert iso["prob_chuva_10mm"] == pytest.approx(0.30)
    assert iso["peso_residual"] == pytest.approx(0.0)
    assert iso["dist_vizinho_mais_proximo_km"] is None

    # 3. Leave-station-out: a própria estação cemaden:V1 não usa a si mesma
    propria = por_id["cemaden:V1"]
    assert propria["chuva_mm"] == pytest.approx(10.0)
    assert propria["peso_residual"] == pytest.approx(0.0)
