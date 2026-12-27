# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor e conversor do INMET (`2026.zip` -> Parquet)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from aresta_pipelines.coletores.inmet import ingerir_inmet_recorte
from aresta_pipelines.fakes.servidor_http_fake import gerar_zip_inmet_bytes


def test_ingerir_inmet_recorte_converte_campos_sanitiza_outliers_e_mantem_idempotencia(tmp_path: Path):
    csv_ok = "\n".join(
        [
            "REGIAO:;SE",
            "UF:;MG",
            "ESTACAO:;BELO HORIZONTE",
            "CODIGO (WMO):;A521",
            "LATITUDE:;-19,88",
            "LONGITUDE:;-43,97",
            "ALTITUDE:;854,0",
            "DATA DE FUNDACAO:;01/01/07",
            "Data;Hora UTC;PRECIP;P;PMAX;PMIN;RAD;T;TD;TMAX;TMIN;TDMAX;TDMIN;URMAX;URMIN;UR;VDIR;VRAJ;VVEL;",
            "curta",
            "2026/10/15;1200 UTC;0;;;;;;;;;;;;;;;;;",
            "2026/11/20;1000 UTC;1,4;912,5;912,6;912,0;1800,0;24,5;18,2;25,0;23,0;18,5;18,0;75;68;70;120;5,5;,9;",
            "2026/11/20;1100 UTC;-1,0;912,0;912,0;912,0;-5,0;25,0;18,0;25,0;24,0;18,0;18,0;105;105;105;90;3,0;1,0;",
            "2026/11/20;9999 UTC;0;912,0;0;0;0;20,0;15,0;0;0;0;0;0;0;50;0;0;1,0;",
            "2026/11/20;12;0;912,0;0;0;0;20,0;15,0;0;0;0;0;0;0;50;0;0;1,0;",
            "2026/11/20;1300 UTC;-9999;abc;;;;;;;;;;;;;;;;",
            "2026/11/20;1400 UTC;poucas_colunas",
            "2026/12/01;0000 UTC;0;912,0;0;0;0;20,0;15,0;0;0;0;0;0;0;50;0;0;1,0;",
        ]
    )
    csv_sem_cod = "\n".join(
        [
            "SEM_DELIMITADOR",
            "UF:;MG",
            "ESTACAO:;X",
            "CODIGO (WMO):;",
            "LATITUDE:;-19",
            "LONGITUDE:;-43",
            "ALTITUDE:;800",
            "DATA DE FUNDACAO:;01/01/07",
            "Data;Hora UTC;",
        ]
    )
    zip_path = tmp_path / "2026.zip"
    zip_path.write_bytes(gerar_zip_inmet_bytes({"A521.CSV": csv_ok, "VAZIO.CSV": csv_sem_cod}))
    out = tmp_path / "parquet"

    # Cobre também virada de ano (12 -> 01) e mês sem dados no ZIP (jan/2027)
    res = ingerir_inmet_recorte(
        data_inicio=date(2026, 11, 20),
        data_fim=date(2027, 1, 1),
        caminho_zip=zip_path,
        dir_saida=out,
    )
    assert res["status"] == "ok"
    assert res["meses_gravados"] == ["2026-11", "2026-12"]
    assert res["total_linhas"] == 3

    df_nov = pl.read_parquet(out / "ano=2026" / "mes=11" / "dados.parquet")
    assert df_nov.height == 2
    assert abs(df_nov["chuva_mm"][0] - 1.4) < 1e-4
    assert abs(df_nov["radiacao_global_wm2"][0] - 500.0) < 1e-2
    assert df_nov["chuva_mm"][1] is None  # chuva negativa sanitizada
    assert df_nov["umidade_rel_pct"][1] is None  # UR > 100 sanitizada

    # Execução repetida no intervalo já gravado é idempotente (ja_existente)
    res2 = ingerir_inmet_recorte(
        data_inicio=date(2026, 11, 1),
        data_fim=date(2026, 12, 31),
        caminho_zip=zip_path,
        dir_saida=out,
    )
    assert res2["status"] == "ja_existente"
    assert res2["total_linhas"] == 0

    # Testa ignorar mês já existente durante re-execução parcial (só 2026-11 existe se rodarmos 11..12)
    (out / "ano=2026" / "mes=12" / "dados.parquet").unlink()
    res3 = ingerir_inmet_recorte(
        data_inicio=date(2026, 11, 1),
        data_fim=date(2026, 12, 31),
        caminho_zip=zip_path,
        dir_saida=out,
    )
    assert res3["meses_gravados"] == ["2026-12"]
