# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do QC simétrico de 31 dias para pluviômetros (INMET e CEMADEN)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from aresta_pipelines.observacoes.alinhamento_temporal import escrever_parquet_atomico
from aresta_pipelines.observacoes.qc_pluviometros import (
    agregar_blocos_6h_limpos,
    avaliar_qc_pluviometros_diario,
    consolidar_combinado_pontual_v1,
    executar_qc_pluviometros_em_disco,
)


def _serie_dias(inicio: date, n_dias: int) -> list[date]:
    return [inicio + timedelta(days=i) for i in range(n_dias)]


def test_qc_pluviometros_aplica_regras_fisicas_completude_e_regra_simetrica_31d():
    # Dado: 10 dias em 5 estações cobrindo todos os cenários da spec
    dias = _serie_dias(date(2026, 11, 1), 10)
    linhas_est: list[dict] = []
    linhas_sat: list[dict] = []

    for i, d in enumerate(dias):
        # 1. Estação saudável (serra orográfica: 2,2x satélite -> dentro de [0,40; 2,50])
        linhas_est.append(
            {
                "estacao_id": "inmet:A618",
                "origem_rede": "inmet",
                "dia_utc": d,
                "chuva_mm": 22.0,
                "horas_validas": 24,
                "flag_extremo_fisico": False,
            }
        )
        linhas_sat.append({"estacao_id": "inmet:A618", "dia_utc": d, "sat_pardig_mm": 10.0, "sat_imerg_mm": 10.0})

        # 2. Estação CEMADEN com báscula disparada em janela seca (est=80 mm, sat=10 mm -> regra simétrica!)
        linhas_est.append(
            {
                "estacao_id": "cemaden:DISP1",
                "origem_rede": "cemaden",
                "dia_utc": d,
                "chuva_mm": 8.0,
                "horas_validas": 24,
                "flag_extremo_fisico": False,
            }
        )
        linhas_sat.append({"estacao_id": "cemaden:DISP1", "dia_utc": d, "sat_pardig_mm": 1.0, "sat_imerg_mm": 1.0})

        # 3. Estação entupida (est=5 mm, sat=100 mm -> submedicao_31d)
        linhas_est.append(
            {
                "estacao_id": "cemaden:ENTUP1",
                "origem_rede": "cemaden",
                "dia_utc": d,
                "chuva_mm": 0.5,
                "horas_validas": 22,
                "flag_extremo_fisico": False,
            }
        )
        linhas_sat.append({"estacao_id": "cemaden:ENTUP1", "dia_utc": d, "sat_pardig_mm": 10.0, "sat_imerg_mm": 10.0})

        # 4. Estação com spike físico no dia 0 e offline (completude insuficiente) no dia 1
        linhas_est.append(
            {
                "estacao_id": "cemaden:ANOM1",
                "origem_rede": "cemaden",
                "dia_utc": d,
                "chuva_mm": 0.0 if i == 1 else (350.0 if i == 2 else 1.0),
                "horas_validas": 12 if i == 1 else 24,
                "flag_extremo_fisico": i == 0,
            }
        )
        linhas_sat.append({"estacao_id": "cemaden:ANOM1", "dia_utc": d, "sat_pardig_mm": 1.0, "sat_imerg_mm": 1.0})

    res = avaliar_qc_pluviometros_diario(pl.DataFrame(linhas_est), pl.DataFrame(linhas_sat))
    por_chave = {(r["estacao_id"], r["dia_utc"]): r for r in res.to_dicts()}

    # Serra orográfica preservada com teto 2,50x
    assert por_chave[("inmet:A618", dias[5])]["qc_aprovado"] is True
    assert por_chave[("inmet:A618", dias[5])]["qc_motivo"] == "aprovado"
    assert por_chave[("inmet:A618", dias[5])]["razao_sat_31d"] == pytest.approx(2.2)

    # Báscula disparada em janela seca rejeitada pela regra simétrica
    assert por_chave[("cemaden:DISP1", dias[5])]["qc_aprovado"] is False
    assert por_chave[("cemaden:DISP1", dias[5])]["qc_motivo"] == "supermedicao_31d"

    # Entupida rejeitada por submedição
    assert por_chave[("cemaden:ENTUP1", dias[5])]["qc_aprovado"] is False
    assert por_chave[("cemaden:ENTUP1", dias[5])]["qc_motivo"] == "submedicao_31d"

    # Spike físico (flag ou >300mm), completude insuficiente (<20h) e janela seca aprovada
    assert por_chave[("cemaden:ANOM1", dias[0])]["qc_motivo"] == "extremo_fisico"
    assert por_chave[("cemaden:ANOM1", dias[1])]["qc_motivo"] == "completude_insuficiente"
    assert por_chave[("cemaden:ANOM1", dias[2])]["qc_motivo"] == "extremo_fisico"
    assert por_chave[("cemaden:ANOM1", dias[5])]["qc_aprovado"] is True
    assert por_chave[("cemaden:ANOM1", dias[5])]["qc_motivo"] == "aprovado_janela_seca"


def test_blocos_6h_exigem_cinco_horas_validas_e_consolidacao_preserva_origem():
    # Dado: 5 horas válidas no bloco 00Z e apenas 4 horas no bloco 06Z
    df_h = pl.DataFrame(
        {
            "estacao_id": ["inmet:A1"] * 9,
            "origem_rede": ["inmet"] * 9,
            "hora_utc": [
                datetime(2026, 11, 1, h, 0, tzinfo=UTC) for h in [0, 1, 2, 3, 4, 6, 7, 8, 9]
            ],
            "chuva_mm": [1.0] * 9,
            "qc_aprovado": [True] * 9,
        }
    )
    blocos = agregar_blocos_6h_limpos(df_h)
    assert blocos.height == 1
    assert blocos["bloco_6h_utc"][0] == datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    assert blocos["chuva_mm"][0] == pytest.approx(5.0)

    comb = consolidar_combinado_pontual_v1(
        pl.DataFrame({"estacao_id": ["inmet:A1"], "origem_rede": ["inmet"], "qc_aprovado": [True]}),
        pl.DataFrame({"estacao_id": ["cemaden:C1"], "origem_rede": ["cemaden"], "qc_aprovado": [False]}),
    )
    assert comb.height == 2
    assert set(comb["origem_rede"].to_list()) == {"inmet", "cemaden"}


def test_pipeline_qc_em_disco_preserva_brutos_e_grava_tres_datasets_atomicos(tmp_path: Path):
    # Dado: diretórios reais em tmp_path com Parquets sintéticos de INMET, CEMADEN, PARDIG e IMERG
    dir_obs = tmp_path / "observacoes"
    dir_malha = tmp_path / "malha"
    dir_out = tmp_path / "observacoes_limpas"

    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "ponto_id": ["inmet:A001"],
                "origem": ["inmet"],
                "codigo_origem": ["A001"],
                "uf": ["MG"],
                "latitude": [-20.0],
                "longitude": [-44.0],
            }
        ),
        dir_malha / "pontos_recorte_a.parquet",
    )

    # 24 horas completas em 2026-11-01 para INMET (carimbo fim-de-hora: 01:00..00:00 do dia seguinte)
    horas = [datetime(2026, 11, 1, 0, 0, tzinfo=UTC) + timedelta(hours=h) for h in range(24)]
    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "codigo_inmet": ["A001"] * 24,
                "timestamp_utc": [h + timedelta(hours=1) for h in horas],
                "chuva_mm": [0.5] * 24,
            }
        ),
        dir_obs / "inmet" / "ano=2026" / "mes=11" / "dados.parquet",
    )
    # 24 horas completas no CEMADEN (1 leitura por hora no minuto :10)
    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "cod_estacao": ["C001"] * 24,
                "uf": ["MG"] * 24,
                "latitude": [-20.0] * 24,
                "longitude": [-44.0] * 24,
                "timestamp_utc": [h + timedelta(minutes=10) for h in horas],
                "chuva_mm": [0.5] * 24,
            }
        ),
        dir_obs / "cemaden" / "ano=2026" / "mes=11" / "dados.parquet",
    )
    # Satélites PARDIG (idx_lat/idx_lon + quadros.parquet) e IMERG (centros xx.x5) na célula (-20.0, -44.0)
    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "quadro_utc": horas,
                "idx_lat": [round((-20.0 + 90.0) * 10.0)] * 24,
                "idx_lon": [round((-44.0 % 360.0) * 10.0)] * 24,
                "chuva_mm": [0.5] * 24,
            }
        ),
        dir_obs / "pardig_nrt" / "ano=2026" / "mes=11" / "dia=01" / "dados.parquet",
    )
    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "quadro_utc": horas,
                "status": ["ok"] * 24,
                "celulas_com_chuva": [1] * 24,
            }
        ),
        dir_obs / "pardig_nrt" / "ano=2026" / "mes=11" / "dia=01" / "quadros.parquet",
    )
    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "quadro_utc": horas,
                "latitude": [-19.95] * 24,
                "longitude": [-43.95] * 24,
                "chuva_mm": [0.5] * 24,
                "qualidade_imerg": [1.0] * 24,
            }
        ),
        dir_obs / "nasa_imerg_late" / "ano=2026" / "mes=11" / "dados.parquet",
    )

    resumo = executar_qc_pluviometros_em_disco(
        dir_observacoes=dir_obs,
        caminho_pontos=dir_malha / "pontos_recorte_a.parquet",
        dir_saida=dir_out,
        inicio_utc=datetime(2026, 11, 1, 0, 0, tzinfo=UTC),
        fim_utc=datetime(2026, 11, 2, 0, 0, tzinfo=UTC),
    )

    assert resumo["inmet_dias_aprovados"] == 1
    assert resumo["cemaden_dias_aprovados"] == 1
    assert (dir_out / "inmet_limpo_v1" / "chuva_diario.parquet").exists()
    assert (dir_out / "cemaden_limpo_v1" / "chuva_diario.parquet").exists()
    assert (dir_out / "combinado_pontual_v1" / "chuva_diario.parquet").exists()
    assert (dir_out / "combinado_pontual_v1" / "chuva_6h.parquet").exists()
    assert (dir_out / "combinado_pontual_v1" / "chuva_horario.parquet").exists()
