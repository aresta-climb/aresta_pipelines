# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do alinhamento temporal estrito em UTC e máscara de lacunas PARDIG."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import duckdb
import polars as pl
import pytest

from aresta_pipelines.observacoes.alinhamento_temporal import (
    FONTES_OBSERVACIONAIS,
    alinhar_tabela_horaria_duckdb,
    construir_mascara_integridade_pardig,
    escrever_parquet_atomico,
    normalizar_hora_canonica_utc,
    sql_hora_canonica_utc,
)


def test_alinhamento_fim_vs_inicio_janela_unifica_cemaden_inmet_merge_e_satelites():
    # Dado: leituras cobrindo exatamente a hora [14:00, 15:00) UTC nas 6 convenções das fontes
    assert normalizar_hora_canonica_utc("inmet", datetime(2026, 11, 10, 15, 0, tzinfo=UTC)) == datetime(
        2026, 11, 10, 14, 0, tzinfo=UTC
    )
    assert normalizar_hora_canonica_utc("inpe_merge", datetime(2026, 11, 10, 15, 0, tzinfo=UTC)) == datetime(
        2026, 11, 10, 14, 0, tzinfo=UTC
    )
    # CEMADEN: 14:10 até 15:00 pertencem a [14:00, 15:00); 14:00 pertence a [13:00, 14:00)
    assert normalizar_hora_canonica_utc("cemaden", datetime(2026, 11, 10, 14, 10, tzinfo=UTC)) == datetime(
        2026, 11, 10, 14, 0, tzinfo=UTC
    )
    assert normalizar_hora_canonica_utc("cemaden", datetime(2026, 11, 10, 15, 0, tzinfo=UTC)) == datetime(
        2026, 11, 10, 14, 0, tzinfo=UTC
    )
    assert normalizar_hora_canonica_utc("cemaden", datetime(2026, 11, 10, 14, 0, tzinfo=UTC)) == datetime(
        2026, 11, 10, 13, 0, tzinfo=UTC
    )
    # PARDIG, IMERG e GLM já usam início da janela [14:00, 15:00)
    assert normalizar_hora_canonica_utc("pardig_nrt", datetime(2026, 11, 10, 14, 45, tzinfo=UTC)) == datetime(
        2026, 11, 10, 14, 0, tzinfo=UTC
    )
    assert normalizar_hora_canonica_utc("nasa_imerg_late", datetime(2026, 11, 10, 14, 30, tzinfo=UTC)) == datetime(
        2026, 11, 10, 14, 0, tzinfo=UTC
    )
    assert normalizar_hora_canonica_utc("goes19_glm", datetime(2026, 11, 10, 14, 59, 59, tzinfo=UTC)) == datetime(
        2026, 11, 10, 14, 0, tzinfo=UTC
    )
    assert set(FONTES_OBSERVACIONAIS) == {
        "inmet",
        "cemaden",
        "inpe_merge",
        "pardig_nrt",
        "nasa_imerg_late",
        "goes19_glm",
    }


def test_alinhamento_duckdb_e_independente_do_fuso_local_da_sessao():
    # Dado: sessão DuckDB propositalmente configurada em America/Sao_Paulo (-03:00)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'America/Sao_Paulo'")
    con.execute(
        """
        CREATE TABLE leituras (ts TIMESTAMPTZ, valor DOUBLE);
        INSERT INTO leituras VALUES
            ('2026-11-10 00:10:00+00', 1.5),
            ('2026-11-10 01:00:00+00', 2.5);
        """
    )

    # Quando: agregamos CEMADEN via helper canônico UTC
    df = alinhar_tabela_horaria_duckdb(con, "leituras", "cemaden", "ts", "valor")

    # Então: ambas as leituras caem em 2026-11-10 00:00:00 UTC (dia 2026-11-10, sem deslocamento de 24h)
    assert df.height == 1
    assert df["hora_utc"][0] == datetime(2026, 11, 10, 0, 0, tzinfo=UTC)
    assert df["dia_utc"][0] == datetime(2026, 11, 10, 0, 0, tzinfo=UTC).date()
    assert df["bloco_6h_utc"][0] == datetime(2026, 11, 10, 0, 0, tzinfo=UTC)
    assert df["chuva_mm"][0] == pytest.approx(4.0)
    assert "INTERVAL 1 HOUR" in sql_hora_canonica_utc("inmet", "ts")


def test_fonte_desconhecida_ou_timestamp_sem_fuso_falha_ruidosamente():
    with pytest.raises(ValueError, match="Fonte observacional desconhecida"):
        sql_hora_canonica_utc("fonte_invalida", "ts")

    with pytest.raises(ValueError, match="Fonte observacional desconhecida"):
        normalizar_hora_canonica_utc("fonte_invalida", datetime(2026, 11, 10, 0, 0, tzinfo=UTC))

    with pytest.raises(ValueError, match="timezone-aware"):
        normalizar_hora_canonica_utc("inmet", datetime(2026, 11, 10, 0, 0))


def test_mascara_integridade_pardig_detecta_quadros_404_sem_imputar_zero(tmp_path: Path):
    # Dado: 2 horas de PARDIG (8 quadros de 15 min), sendo 1 quadro com status 404 na segunda hora
    arq = tmp_path / "pardig.parquet"
    df_in = pl.DataFrame(
        {
            "quadro_utc": [
                datetime(2026, 11, 10, 10, 0, tzinfo=UTC),
                datetime(2026, 11, 10, 10, 15, tzinfo=UTC),
                datetime(2026, 11, 10, 10, 30, tzinfo=UTC),
                datetime(2026, 11, 10, 10, 45, tzinfo=UTC),
                datetime(2026, 11, 10, 11, 0, tzinfo=UTC),
                datetime(2026, 11, 10, 11, 15, tzinfo=UTC),
                datetime(2026, 11, 10, 11, 30, tzinfo=UTC),
                datetime(2026, 11, 10, 11, 45, tzinfo=UTC),
            ],
            "status": ["ok", "ok", "ok", "ok", "ok", "ausente_404", "ok", "ok"],
        }
    )
    escrever_parquet_atomico(df_in, arq)
    assert arq.exists()
    assert not arq.with_suffix(".parquet.tmp").exists()

    # Quando: construímos a máscara horária de integridade para [10:00, 13:00) UTC (incluindo hora 12:00 ausente)
    mascara = construir_mascara_integridade_pardig(
        glob_parquets=str(arq),
        inicio_utc=datetime(2026, 11, 10, 10, 0, tzinfo=UTC),
        fim_utc=datetime(2026, 11, 10, 13, 0, tzinfo=UTC),
    )

    # Então: hora 10h é íntegra (4/4), hora 11h tem 1 lacuna (3/4, íntegra=False) e hora 12h tem 0/4
    assert mascara.height == 3
    por_hora = {r["hora_utc"]: r for r in mascara.to_dicts()}
    assert por_hora[datetime(2026, 11, 10, 10, 0, tzinfo=UTC)]["quadros_validos"] == 4
    assert por_hora[datetime(2026, 11, 10, 10, 0, tzinfo=UTC)]["hora_integra"] is True
    assert por_hora[datetime(2026, 11, 10, 11, 0, tzinfo=UTC)]["quadros_validos"] == 3
    assert por_hora[datetime(2026, 11, 10, 11, 0, tzinfo=UTC)]["hora_integra"] is False
    assert por_hora[datetime(2026, 11, 10, 12, 0, tzinfo=UTC)]["quadros_validos"] == 0
    assert por_hora[datetime(2026, 11, 10, 12, 0, tzinfo=UTC)]["hora_integra"] is False
