# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Classificador calibrado de UX (4 níveis) e combinação diária (`06h–18h BRT`) para risco de raios.

Traduz as 3 probabilidades calibradas emitidas pela `MLP Residual Multi-Head ONNX` (`<= 25 km`,
`<= 15 km` no pico e tempestade forte `N >= 10`) em níveis humanos validados nas `2.720` tardes
reais dos `32` picos públicos de escalada, evitando tanto o falso alarmismo quanto a falsa segurança.
"""

from __future__ import annotations

from dataclasses import dataclass

LIMIAR_BAIXO = 0.15
LIMIAR_ATENCAO = 0.40
LIMIAR_ALTO = 0.70
LIMIAR_TEMPESTADE_FORTE = 0.50


@dataclass(frozen=True)
class AvaliacaoRiscoTurnoRaios:
    """Classificação completa de risco de raios para um turno de `6 h` BRT."""

    nivel: str  # "baixo" | "atencao" | "alto" | "muito_alto"
    rotulo_pt: str
    prob_25km: float
    prob_15km: float
    prob_forte_n10: float
    tempestade_forte_provavel: bool
    confianca_horizonte: str  # "firme" | "planejamento" | "tendencia"
    mensagem_curta: str
    orientacao_pratica: str


@dataclass(frozen=True)
class AvaliacaoRiscoDiaEscalada:
    """Combinação dos turnos `manhã (06–12h)` e `tarde (12–18h)` em visão diária do escalador."""

    manha: AvaliacaoRiscoTurnoRaios
    tarde: AvaliacaoRiscoTurnoRaios
    risco_dia: AvaliacaoRiscoTurnoRaios
    alpine_start_recomendado: bool
    resumo_janela_pt: str


def _validar_prob(valor: float, nome: str) -> float:
    v = float(valor)
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"Probabilidade '{nome}' fora do intervalo [0, 1]: {v}")
    return v


def classificar_confianca_horizonte(lead_horas: int | float) -> str:
    """Classifica o grau de firmeza temporal: `firme` (`D0–D2`), `planejamento` (`D3–D5`) e `tendencia` (`D6–D7`)."""
    if lead_horas <= 54:
        return "firme"
    if lead_horas <= 126:
        return "planejamento"
    return "tendencia"


def classificar_risco_turno_raios(
    prob_25km: float,
    prob_15km: float,
    prob_forte_n10: float,
    *,
    lead_horas: int | float,
) -> AvaliacaoRiscoTurnoRaios:
    """Mapeia as 3 cabeças calibradas para os 4 níveis de UX (`< 15%`, `15–40%`, `40–70%`, `>= 70%`)."""
    p25 = _validar_prob(prob_25km, "prob_25km")
    p15 = _validar_prob(prob_15km, "prob_15km")
    pf = _validar_prob(prob_forte_n10, "prob_forte_n10")
    forte = pf >= LIMIAR_TEMPESTADE_FORTE
    conf = classificar_confianca_horizonte(lead_horas)

    if p25 < LIMIAR_BAIXO:
        nivel, rotulo = "baixo", "Baixo"
        msg = "Risco baixo de raios."
        orient = "Pouca chance de tempestade elétrica (~1% diretamente no pico), mas observe mudanças súbitas no céu."
    elif p25 < LIMIAR_ATENCAO:
        nivel, rotulo = "atencao", "Atenção"
        msg = "Atenção para pancadas isoladas."
        orient = "Cerca de 1 em cada 4 turnos assim registra raios na região (~1 em 9 no pico). Prefira começar cedo e acompanhe os raios ao vivo."
    elif p25 < LIMIAR_ALTO:
        nivel, rotulo = "alto", "Alto"
        msg = "Risco alto de raios · Tempestade forte possível." if forte else "Risco alto de raios neste turno."
        orient = "Mais da metade dos turnos assim tem raios na região (~40% no pico). Planeje sair da parede antes do horário crítico ou prefira setor com escape rápido."
    else:
        nivel, rotulo = "muito_alto", "Muito Alto"
        msg = "Tempestade forte muito provável." if forte else "Risco muito alto de raios neste turno."
        orient = "Cerca de 8 em cada 10 turnos assim têm tempestade forte (~75% no pico). Evite cumes e paredes expostas neste turno; priorize a manhã se estiver limpa."

    return AvaliacaoRiscoTurnoRaios(
        nivel=nivel,
        rotulo_pt=rotulo,
        prob_25km=round(p25, 4),
        prob_15km=round(p15, 4),
        prob_forte_n10=round(pf, 4),
        tempestade_forte_provavel=forte,
        confianca_horizonte=conf,
        mensagem_curta=msg,
        orientacao_pratica=orient,
    )


def _combinar_prob_uniao(p_manha: float, p_tarde: float) -> float:
    return min(1.0, max(0.0, 1.0 - (1.0 - p_manha) * (1.0 - p_tarde)))


def combinar_risco_dia_escalada(
    *,
    p_manha_25km: float,
    p_manha_15km: float,
    p_manha_forte: float,
    p_tarde_25km: float,
    p_tarde_15km: float,
    p_tarde_forte: float,
    lead_horas_tarde: int | float,
) -> AvaliacaoRiscoDiaEscalada:
    """Combina `manhã (06–12h)` e `tarde (12–18h)` no risco diário e detecta *alpine start*."""
    lead_manha = max(0.0, float(lead_horas_tarde) - 6.0)
    av_m = classificar_risco_turno_raios(p_manha_25km, p_manha_15km, p_manha_forte, lead_horas=lead_manha)
    av_t = classificar_risco_turno_raios(p_tarde_25km, p_tarde_15km, p_tarde_forte, lead_horas=lead_horas_tarde)

    av_dia = classificar_risco_turno_raios(
        _combinar_prob_uniao(av_m.prob_25km, av_t.prob_25km),
        _combinar_prob_uniao(av_m.prob_15km, av_t.prob_15km),
        _combinar_prob_uniao(av_m.prob_forte_n10, av_t.prob_forte_n10),
        lead_horas=lead_horas_tarde,
    )
    alpine_start = av_m.nivel == "baixo" and av_t.nivel in ("alto", "muito_alto")
    if alpine_start:
        resumo = "Manhã limpa, risco concentrado à tarde: comece cedo e desça antes do almoço."
    elif av_dia.nivel in ("alto", "muito_alto"):
        resumo = "Risco elevado de raios ao longo do dia: evite vias expostas e cumes."
    else:
        resumo = "Janela favorável para escalada ao longo do dia, acompanhando mudanças locais."

    return AvaliacaoRiscoDiaEscalada(
        manha=av_m,
        tarde=av_t,
        risco_dia=av_dia,
        alpine_start_recomendado=alpine_start,
        resumo_janela_pt=resumo,
    )
