# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do agregador geodésico GOES-19 GLM e rótulos canônicos de raios."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from aresta_pipelines.observacoes.alinhamento_temporal import escrever_parquet_atomico
from aresta_pipelines.observacoes.golden_label_glm import (
    agregar_flashes_glm_horario,
    construir_raios_glm_horario_v1,
    derivar_rotulos_tempestade,
)


def test_agregacao_geodesica_horaria_respeita_raios_distancia_minima_e_meia_noite_utc():
    # Dado: 2 pontos públicos (1 perto dos flashes, 1 isolado longe de todos) + fronteira 23:59:59 UTC
    pontos = pl.DataFrame(
        {
            "ponto_id": ["pico:andorinhas", "pico:distante"],
            "latitude": [-20.0, -5.0],
            "longitude": [-44.0, -60.0],
        }
    )
    # 0,05° lat ≈ 5,56 km (<=10km); 0,12° ≈ 13,34 km (<=15km); 0,20° ≈ 22,24 km (<=25km); 0,60° ≈ 66,7 km (>50km)
    flashes = pl.DataFrame(
        {
            "timestamp_utc": [
                datetime(2026, 11, 10, 23, 59, 59, tzinfo=UTC),  # hora 23:00 do dia 10
                datetime(2026, 11, 11, 0, 10, 0, tzinfo=UTC),  # hora 00:00 do dia 11
                datetime(2026, 11, 11, 0, 20, 0, tzinfo=UTC),  # hora 00:00 do dia 11
                datetime(2026, 11, 11, 0, 30, 0, tzinfo=UTC),  # hora 00:00 do dia 11 (fora de 50 km)
            ],
            "latitude": [-20.05, -20.12, -20.20, -20.60],
            "longitude": [-44.0, -44.0, -44.0, -44.0],
            "energia_fj": [10.0, 20.0, 30.0, 999.0],
        }
    )

    df_h = agregar_flashes_glm_horario(
        flashes=flashes,
        pontos=pontos,
        inicio_utc=datetime(2026, 11, 10, 23, 0, tzinfo=UTC),
        fim_utc=datetime(2026, 11, 11, 2, 0, tzinfo=UTC),
    )

    assert df_h.height == 6
    por_h = {(r["ponto_id"], r["hora_utc"]): r for r in df_h.to_dicts()}

    # Hora 23:00 (fronteira de meia-noite): 1 flash a ~5,56 km
    h23 = por_h[("pico:andorinhas", datetime(2026, 11, 10, 23, 0, tzinfo=UTC))]
    assert h23["flashes_10km"] == 1
    assert h23["flashes_50km"] == 1
    assert h23["energia_fj_15km"] == pytest.approx(10.0)
    assert 5.4 < h23["dist_min_km"] < 5.7

    # Hora 00:00: 1 flash a 13,34 km + 1 flash a 22,24 km (o de 66,7 km fica fora!)
    h00 = por_h[("pico:andorinhas", datetime(2026, 11, 11, 0, 0, tzinfo=UTC))]
    assert h00["flashes_10km"] == 0
    assert h00["flashes_15km"] == 1
    assert h00["flashes_25km"] == 2
    assert h00["flashes_50km"] == 2
    assert h00["energia_fj_15km"] == pytest.approx(20.0)
    assert h00["energia_fj_25km"] == pytest.approx(50.0)
    assert 13.1 < h00["dist_min_km"] < 13.6

    # Hora 01:00 sem flashes e ponto distante sem flashes: contagens zeradas e dist_min_km nulo
    h01 = por_h[("pico:andorinhas", datetime(2026, 11, 11, 1, 0, tzinfo=UTC))]
    assert h01["flashes_50km"] == 0
    assert h01["dist_min_km"] is None
    assert por_h[("pico:distante", datetime(2026, 11, 11, 0, 0, tzinfo=UTC))]["flashes_50km"] == 0

    # DataFrame de flashes vazio preserva grade zerada sem erro
    vazio = agregar_flashes_glm_horario(
        flashes=flashes.head(0),
        pontos=pontos.head(1),
        inicio_utc=datetime(2026, 11, 10, 23, 0, tzinfo=UTC),
        fim_utc=datetime(2026, 11, 11, 0, 0, tzinfo=UTC),
    )
    assert vazio.height == 1
    assert vazio["flashes_50km"][0] == 0


def test_rotulos_canonicos_suprimem_flash_isolado_e_constroem_parquet_em_disco(tmp_path: Path):
    pontos = pl.DataFrame({"ponto_id": ["pico:p1"], "latitude": [-20.0], "longitude": [-44.0]})
    # Bloco 00h-03h: apenas 1 flash isolado em 25 km (tempestade_25km_n2 = False!)
    # Bloco 03h-06h: 10 flashes em 10 km (dispara 25km_n2, 15km_n2 e forte_25km_n10!)
    arq_dia = tmp_path / "goes19_glm" / "ano=2026" / "mes=11" / "dia=10" / "flashes.parquet"
    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "timestamp_utc": [datetime(2026, 11, 10, 1, 0, tzinfo=UTC)]
                + [datetime(2026, 11, 10, 4, m, tzinfo=UTC) for m in range(10)],
                "latitude": [-20.20] + [-20.02] * 10,
                "longitude": [-44.0] * 11,
                "energia_fj": [5.0] * 11,
            }
        ),
        arq_dia,
    )

    destino = tmp_path / "out" / "raios_glm_horario_v1" / "dados.parquet"
    df_h = construir_raios_glm_horario_v1(
        glob_flashes=str(tmp_path / "goes19_glm" / "**" / "flashes.parquet"),
        pontos=pontos,
        inicio_utc=datetime(2026, 11, 10, 0, 0, tzinfo=UTC),
        fim_utc=datetime(2026, 11, 10, 6, 0, tzinfo=UTC),
        destino_parquet=destino,
    )
    assert destino.exists()
    assert df_h.height == 6

    rot_3h = derivar_rotulos_tempestade(df_h, janela_h=3)
    assert rot_3h.height == 2
    b0 = rot_3h.row(0, named=True)
    b1 = rot_3h.row(1, named=True)
    assert b0["flashes_25km"] == 1
    assert b0["tempestade_25km_n2"] is False
    assert b0["tempestade_15km_n2"] is False
    assert b0["tempestade_forte_25km_n10"] is False
    assert b1["tempestade_25km_n2"] is True
    assert b1["tempestade_15km_n2"] is True
    assert b1["tempestade_forte_25km_n10"] is True

    with pytest.raises(ValueError, match="janela_h"):
        derivar_rotulos_tempestade(df_h, janela_h=4)
