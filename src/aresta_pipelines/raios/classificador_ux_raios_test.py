# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD) do classificador calibrado de UX e combinação diária de raios."""

from __future__ import annotations

import pytest

from aresta_pipelines.raios.classificador_ux_raios import (
    classificar_confianca_horizonte,
    classificar_risco_turno_raios,
    combinar_risco_dia_escalada,
)


def test_classificar_risco_turno_4_niveis_tempestade_forte_e_confianca():
    # Nível 1: Baixo (< 15%) — nunca afirma "zero risco"
    r_baixo = classificar_risco_turno_raios(0.04, 0.01, 0.02, lead_horas=15)
    assert r_baixo.nivel == "baixo"
    assert r_baixo.rotulo_pt == "Baixo"
    assert r_baixo.tempestade_forte_provavel is False
    assert r_baixo.confianca_horizonte == "firme"
    assert "zero" not in r_baixo.mensagem_curta.lower()

    # Nível 2: Atenção (15–40%) em D-3 (planejamento)
    r_atencao = classificar_risco_turno_raios(0.25, 0.12, 0.16, lead_horas=75)
    assert r_atencao.nivel == "atencao"
    assert r_atencao.confianca_horizonte == "planejamento"

    # Nível 3: Alto (40–70%) em D-6 (tendência)
    r_alto = classificar_risco_turno_raios(0.58, 0.39, 0.48, lead_horas=147)
    assert r_alto.nivel == "alto"
    assert r_alto.tempestade_forte_provavel is False
    assert r_alto.confianca_horizonte == "tendencia"

    # Nível 4: Muito Alto (>= 70%) + tempestade forte (>= 50%)
    r_muito_alto = classificar_risco_turno_raios(0.84, 0.74, 0.78, lead_horas=27)
    assert r_muito_alto.nivel == "muito_alto"
    assert r_muito_alto.tempestade_forte_provavel is True
    assert "tempestade forte" in r_muito_alto.mensagem_curta.lower()

    # Confiança por horizonte nos limites exatos
    assert classificar_confianca_horizonte(54) == "firme"
    assert classificar_confianca_horizonte(55) == "planejamento"
    assert classificar_confianca_horizonte(126) == "planejamento"
    assert classificar_confianca_horizonte(127) == "tendencia"

    # Fail-Fast para probabilidades fora de [0, 1]
    with pytest.raises(ValueError, match="intervalo"):
        classificar_risco_turno_raios(1.2, 0.1, 0.1, lead_horas=15)


def test_combinar_risco_dia_escalada_detecta_alpine_start_e_dia_limpo():
    # Manhã limpa (4%) + tarde elétrica (84%, forte 76%) -> alpine start recomendado!
    dia_alpine = combinar_risco_dia_escalada(
        p_manha_25km=0.04,
        p_manha_15km=0.01,
        p_manha_forte=0.02,
        p_tarde_25km=0.84,
        p_tarde_15km=0.74,
        p_tarde_forte=0.76,
        lead_horas_tarde=27,
    )
    assert dia_alpine.alpine_start_recomendado is True
    assert dia_alpine.risco_dia.nivel == "muito_alto"
    assert dia_alpine.risco_dia.prob_25km > 0.84
    assert "manhã" in dia_alpine.resumo_janela_pt.lower()

    # Manhã já com risco alto + tarde alta -> sem alpine start
    dia_fechado = combinar_risco_dia_escalada(
        p_manha_25km=0.55,
        p_manha_15km=0.35,
        p_manha_forte=0.40,
        p_tarde_25km=0.80,
        p_tarde_15km=0.65,
        p_tarde_forte=0.70,
        lead_horas_tarde=15,
    )
    assert dia_fechado.alpine_start_recomendado is False
    assert "evite" in dia_fechado.resumo_janela_pt.lower()

    # Dia todo limpo
    dia_limpo = combinar_risco_dia_escalada(
        p_manha_25km=0.03,
        p_manha_15km=0.01,
        p_manha_forte=0.01,
        p_tarde_25km=0.08,
        p_tarde_15km=0.02,
        p_tarde_forte=0.03,
        lead_horas_tarde=15,
    )
    assert dia_limpo.alpine_start_recomendado is False
    assert dia_limpo.risco_dia.nivel == "baixo"
    assert "favorável" in dia_limpo.resumo_janela_pt.lower()
