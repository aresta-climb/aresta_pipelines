# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais da calibração Quantile Mapping regional preservadora de zeros."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.observacoes.calibracao_satelites import (
    aplicar_qm_regional,
    atribuir_blocos_espaciais_0p5,
    calibrar_serie_5fold_espacial,
    carregar_artefato_qm_json,
    classificar_macro_regiao,
    salvar_artefato_qm_json,
)


def test_classificacao_macro_regiao_e_blocos_espaciais_0p5():
    assert classificar_macro_regiao("AM") == "Norte"
    assert classificar_macro_regiao("BA") == "Nordeste"
    assert classificar_macro_regiao("GO") == "Centro-Oeste"
    assert classificar_macro_regiao("MG") == "Sudeste"
    assert classificar_macro_regiao("RS") == "Sul"
    assert classificar_macro_regiao("XX") == "Outro"

    blocos = atribuir_blocos_espaciais_0p5(np.array([-20.1, -20.4, -20.6]), np.array([-44.1, -44.2, -44.1]))
    # -20.1 e -20.4 pertencem ao mesmo bloco [-20.5, -20.0); -20.6 cai em outro bloco
    assert blocos[0] == blocos[1]
    assert blocos[0] != blocos[2]


def test_quantile_mapping_regional_corrige_vies_norte_e_sul_preservando_zeros(tmp_path: Path):
    # Dado: 10 blocos espaciais (5 no Norte com viés -40%, 5 no Sul com viés -15%) + muitos dias secos (0,0 mm)
    rng = np.random.default_rng(42)
    linhas = []
    for idx_bloco in range(10):
        eh_norte = idx_bloco < 5
        uf = "AM" if eh_norte else "RS"
        lat = (-3.0 - idx_bloco * 0.6) if eh_norte else (-29.0 - (idx_bloco - 5) * 0.6)
        lon = -60.0 if eh_norte else -52.0
        fator_submedicao = 0.60 if eh_norte else 0.85
        for _ in range(40):
            obs = 0.0 if rng.random() < 0.4 else float(rng.exponential(12.0) + 0.5)
            sat = obs * fator_submedicao
            linhas.append(
                {
                    "uf": uf,
                    "latitude": lat,
                    "longitude": lon,
                    "merge_mm": sat,
                    "chuva_obs_mm": obs,
                }
            )
    df = pl.DataFrame(linhas)

    # Quando: calibramos via Quantile Mapping regional estritamente out-of-fold 5-Fold espacial
    calibrado, artefato = calibrar_serie_5fold_espacial(
        df=df,
        coluna_entrada="merge_mm",
        coluna_alvo="chuva_obs_mm",
        n_splits=5,
    )

    # Então: zeros continuam exatamente zero, e o viés regional converge para [0,95; 1,05]
    zeros = calibrado.filter(pl.col("merge_mm") == 0.0)
    assert (zeros["chuva_calibrada_mm"] == 0.0).all()

    for uf_alvo in ("AM", "RS"):
        sub = calibrado.filter(pl.col("uf") == uf_alvo)
        vies = float(sub["chuva_calibrada_mm"].sum() / sub["chuva_obs_mm"].sum())
        assert 0.95 <= vies <= 1.05

    # Persistência JSON determinística e aplicação em região não vista (usa fallback nacional)
    arq = salvar_artefato_qm_json(artefato, tmp_path / "inpe_merge_qm.json")
    carregado = carregar_artefato_qm_json(arq)
    prev_fallback = aplicar_qm_regional(
        np.array([0.0, 5.0, 20.0]),
        np.array(["RegiaoInedita", "RegiaoInedita", "RegiaoInedita"]),
        carregado,
    )
    assert prev_fallback[0] == pytest.approx(0.0)
    assert prev_fallback[1] > 5.0
    assert prev_fallback[2] > prev_fallback[1]
