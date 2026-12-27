# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do ingestor manual de CSVs e ZIPs do CEMADEN."""

from __future__ import annotations

import zipfile
from pathlib import Path

import polars as pl

from aresta_pipelines.coletores.cemaden_csv import ingerir_csvs_manuais_cemaden


def test_ingerir_csvs_manuais_cemaden_aguarda_quando_pasta_vazia(tmp_path: Path):
    res = ingerir_csvs_manuais_cemaden(dir_entrada=tmp_path / "vazio", dir_saida=tmp_path / "out")
    assert res["status"] == "aguardando_csvs_manuais"
    assert res["arquivos_encontrados"] == 0


def test_ingerir_csvs_manuais_cemaden_processa_csv_e_zip_com_idempotencia(tmp_path: Path):
    dir_in = tmp_path / "in"
    dir_in.mkdir()
    dir_out = tmp_path / "out"

    # CSV com ponto-e-vírgula, deduplicação e linhas inválidas
    (dir_in / "MG_2026_11.csv").write_text(
        "municipio;codEstacao;uf;nomeEstacao;latitude;longitude;datahora;valorMedida\n"
        "BH;310620001A;MG;Centro;-19,92;-43,94;2026-11-20 12:00:00.0;2,4\n"
        "BH;310620001A;MG;Centro;-19,92;-43,94;2026-11-20 12:00:00.0;2,6\n"
        "BH;310620001A;MG;Centro;-19,92;-43,94;2026-11-20 12:05:00.0;abc\n"
        "BH;310620001A;MG;Centro;abc;;data_ruim;1,0\n"
        "BH;310620001A;MG;Centro;-19,92;-43,94;2026-11-20 12:10:00;-0,5\n"
        "BH;310620001A;MG;Centro;-19,92;-43,94;2026-11-20 12:20:00;\n",
        encoding="utf-8",
    )
    # CSV sem cabeçalho / colunas inválidas e arquivo ignorado (.txt)
    (dir_in / "vazio.csv").write_text("", encoding="utf-8")
    (dir_in / "colunas_erradas.csv").write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    (dir_in / "notas.txt").write_text("ignorar", encoding="utf-8")

    # ZIP contendo CSV separado por vírgula e um arquivo não-CSV interno
    with zipfile.ZipFile(dir_in / "RJ_2026_12.zip", "w") as zf:
        zf.writestr("README.txt", "ignorar")
        zf.writestr(
            "RJ_2026_12.csv",
            "codEstacao,uf,datahora,valorMedida\n"
            "330455701A,RJ,20/12/2026 15:00:00,5.2\n",
        )

    res1 = ingerir_csvs_manuais_cemaden(dir_entrada=dir_in, dir_saida=dir_out)
    assert res1["status"] == "ok"
    assert res1["particoes_gravadas"] == 2
    assert res1["total_linhas"] == 2

    df_mg = pl.read_parquet(dir_out / "ano=2026" / "mes=11" / "uf=MG" / "dados.parquet")
    assert df_mg.height == 1
    assert abs(df_mg["chuva_mm"][0] - 2.6) < 1e-4

    df_rj = pl.read_parquet(dir_out / "ano=2026" / "mes=12" / "uf=RJ" / "dados.parquet")
    assert df_rj.height == 1
    assert abs(df_rj["chuva_mm"][0] - 5.2) < 1e-4

    # Segunda execução sem sobrescrever pula partições existentes
    res2 = ingerir_csvs_manuais_cemaden(dir_entrada=dir_in, dir_saida=dir_out, sobrescrever=False)
    assert res2["particoes_gravadas"] == 0
