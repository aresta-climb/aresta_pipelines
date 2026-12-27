# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais da auditoria DuckDB da base Parquet local e do piloto."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from aresta_pipelines.auditoria.resumo_base import (
    resumir_diretorio_parquet,
    validar_sanidade_piloto,
)


def test_resumir_diretorio_parquet_trata_inexistente_vazio_e_particoes_reais(tmp_path: Path):
    assert resumir_diretorio_parquet(tmp_path / "nao_existe") == []

    base = tmp_path / "parquet"
    p_inmet = base / "observacoes" / "inmet" / "ano=2026" / "mes=11"
    p_om = base / "previsoes" / "open_meteo" / "modelo=ecmwf_ifs025" / "ano=2026" / "mes=12" / "dia=20"
    p_inmet.mkdir(parents=True)
    p_om.mkdir(parents=True)

    pl.DataFrame({"a": [1, 2]}).write_parquet(p_inmet / "dados.parquet")
    pl.DataFrame({"a": [1, 2, 3]}).write_parquet(p_om / "dados.parquet")

    res = {item["conjunto"]: item for item in resumir_diretorio_parquet(base)}
    assert res["observacoes/inmet"]["linhas"] == 2
    assert res["observacoes/cemaden"]["linhas"] == 0
    assert res["previsoes/open_meteo/modelo=ecmwf_ifs025"]["linhas"] == 3


def test_validar_sanidade_piloto_audita_todas_as_fontes_inclusive_modelos_sem_precipitacao(tmp_path: Path):
    ts = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    (tmp_path / "inmet" / "ano=2026" / "mes=11").mkdir(parents=True)
    pl.DataFrame(
        {
            "codigo_inmet": ["A001"],
            "temp_c": [24.5],
            "chuva_mm": [1.2],
            "radiacao_global_wm2": [600.0],
        }
    ).write_parquet(tmp_path / "inmet" / "ano=2026" / "mes=11" / "dados.parquet")

    (tmp_path / "pardig_nrt" / "ano=2026" / "mes=12" / "dia=20").mkdir(parents=True)
    pl.DataFrame({"quadro_utc": [ts], "chuva_mm": [2.5]}).write_parquet(
        tmp_path / "pardig_nrt" / "ano=2026" / "mes=12" / "dia=20" / "dados.parquet"
    )

    (tmp_path / "weathernext_3" / "ano=2026" / "mes=12" / "dia=20").mkdir(parents=True)
    pl.DataFrame(
        {
            "celula_id": ["g0.1:-20.000,-44.000"],
            "reference_time_utc": [ts],
            "lead_hours": [1],
            "temp_c": [25.0],
            "chuva_mm": [0.4],
        }
    ).write_parquet(tmp_path / "weathernext_3" / "ano=2026" / "mes=12" / "dia=20" / "dados.parquet")

    # Open-Meteo com chuva/temp e modelo complementar (ncep_gfs025) sem precipitation/temperature_2m
    (tmp_path / "open_meteo" / "modelo=ecmwf_ifs025" / "ano=2026" / "mes=12" / "dia=20").mkdir(parents=True)
    pl.DataFrame(
        {"celula_id": ["c1"], "lead_hours": [3], "temperature_2m": [23.0], "precipitation": [0.8]}
    ).write_parquet(
        tmp_path / "open_meteo" / "modelo=ecmwf_ifs025" / "ano=2026" / "mes=12" / "dia=20" / "dados.parquet"
    )

    (tmp_path / "open_meteo" / "modelo=ncep_gfs025" / "ano=2026" / "mes=12" / "dia=20").mkdir(parents=True)
    pl.DataFrame({"celula_id": ["c1"], "lead_hours": [1], "pressure_msl": [1012.0]}).write_parquet(
        tmp_path / "open_meteo" / "modelo=ncep_gfs025" / "ano=2026" / "mes=12" / "dia=20" / "dados.parquet"
    )

    rel = validar_sanidade_piloto(tmp_path)
    assert rel["inmet"]["estacoes"] == 1
    assert rel["pardig_nrt"]["quadros_com_chuva"] == 1
    assert rel["weathernext_3"]["rodadas"] == 1
    assert rel["open_meteo"]["ecmwf_ifs025"]["temp_max_c"] == 23.0
    assert rel["open_meteo"]["ncep_gfs025"]["temp_max_c"] is None
    assert rel["open_meteo"]["ncep_gfs025"]["chuva_max_mm"] is None
