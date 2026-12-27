# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes offline determinísticos dos coletores (INMET ZIP, CEMADEN CSV e cadastro picos)."""

from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import polars as pl

from aresta_pipelines.coletores.cemaden_csv import ingerir_csvs_manuais_cemaden
from aresta_pipelines.coletores.inmet import ingerir_inmet_recorte
from aresta_pipelines.malha.cadastro_picos import _normalizar_uf, decodificar_indice_binarypb


def _codificar_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _zigzag(n: int) -> int:
    return (n << 1) ^ (n >> 31)


def _campo_bytes(num: int, payload: bytes) -> bytes:
    return _codificar_varint((num << 3) | 2) + _codificar_varint(len(payload)) + payload


def _campo_varint(num: int, valor: int) -> bytes:
    return _codificar_varint((num << 3) | 0) + _codificar_varint(valor)


def test_decodificar_indice_binarypb_sintetico():
    coord = _campo_varint(1, _zigzag(-199102880)) + _campo_varint(2, _zigzag(-435758240))
    resumo = (
        _campo_bytes(1, b"br_mg_teste")
        + _campo_bytes(2, b"Pico Teste")
        + _campo_bytes(14, b"Belo Horizonte")
        + _campo_bytes(15, b"Minas Gerais")
        + _campo_bytes(10, coord)
    )
    indice = _campo_bytes(2, resumo)

    picos = decodificar_indice_binarypb(indice)
    assert len(picos) == 1
    assert picos[0].ponto_id == "pico:br_mg_teste"
    assert picos[0].uf == "MG"
    assert abs(picos[0].latitude - (-19.910288)) < 1e-6
    assert abs(picos[0].longitude - (-43.575824)) < 1e-6
    assert _normalizar_uf("Rio de Janeiro") == "RJ"


def test_ingerir_inmet_recorte_converte_virgula_e_radiacao(tmp_path: Path):
    conteudo_csv = "\n".join(
        [
            "REGIAO:;SE",
            "UF:;MG",
            "ESTACAO:;BELO HORIZONTE",
            "CODIGO (WMO):;A521",
            "LATITUDE:;-19,883889",
            "LONGITUDE:;-43,969444",
            "ALTITUDE:;854,0",
            "DATA DE FUNDACAO:;01/01/07",
            "Data;Hora UTC;PRECIP;P;PMAX;PMIN;RAD;T;TD;TMAX;TMIN;TDMAX;TDMIN;URMAX;URMIN;UR;VDIR;VRAJ;VVEL;",
            "2026/11/20;1200 UTC;1,4;912,5;912,6;912,0;1800,0;24,5;18,2;25,0;23,0;18,5;18,0;75;68;70;120;5,5;,9;",
            "2026/11/20;1300 UTC;-9999;;;;;;;;;;;;;;;;;;",
        ]
    )
    zip_path = tmp_path / "2026.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("INMET_SE_MG_A521_BH_01-01-2026_A_30-11-2026.CSV", conteudo_csv.encode("latin-1"))

    res = ingerir_inmet_recorte(
        data_inicio=date(2026, 11, 20),
        data_fim=date(2026, 11, 20),
        caminho_zip=zip_path,
        dir_saida=tmp_path / "out",
    )
    assert res["status"] == "ok"
    assert res["total_linhas"] == 1
    df = pl.read_parquet(tmp_path / "out" / "ano=2026" / "mes=11" / "dados.parquet")
    assert df["ponto_id"][0] == "inmet:A521"
    assert abs(df["chuva_mm"][0] - 1.4) < 1e-4
    assert abs(df["radiacao_global_wm2"][0] - 500.0) < 1e-2
    assert abs(df["vento_vel_ms"][0] - 0.9) < 1e-4


def test_ingerir_csvs_manuais_cemaden_particiona_por_mes_e_uf(tmp_path: Path):
    dir_in = tmp_path / "cem_in"
    dir_in.mkdir()
    (dir_in / "MG_2026_11.csv").write_text(
        "municipio;codEstacao;uf;nomeEstacao;latitude;longitude;datahora;valorMedida\n"
        "BELO HORIZONTE;310620001A;MG;Centro;-19,92;-43,94;2026-11-20 12:00:00.0;2,4\n"
        "BELO HORIZONTE;310620001A;MG;Centro;-19,92;-43,94;2026-11-20 12:10:00.0;0,0\n",
        encoding="utf-8",
    )
    res = ingerir_csvs_manuais_cemaden(dir_entrada=dir_in, dir_saida=tmp_path / "cem_out")
    assert res["status"] == "ok"
    assert res["total_linhas"] == 2
    df = pl.read_parquet(tmp_path / "cem_out" / "ano=2026" / "mes=11" / "uf=MG" / "dados.parquet")
    assert df.height == 2
    assert abs(df["chuva_mm"].sum() - 2.4) < 1e-4
