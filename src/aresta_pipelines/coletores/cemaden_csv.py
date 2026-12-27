# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Ingestor local para CSVs e ZIPs pluviométricos do CEMADEN baixados manualmente pelo usuário.

O portal oficial do CEMADEN (`https://mapainterativo.cemaden.gov.br/`) utiliza CAPTCHA e jamais
é automatizado. Este módulo converte arquivos `.csv` e `.zip` depositados em
`dados/brutos/cemaden_manual/` para Parquet comprimido (`zstd`) particionado por
`ano=AAAA/mes=MM/uf=XX/dados.parquet`.
"""

from __future__ import annotations

import csv
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from aresta_pipelines.configuracao import DIR_BRUTOS_CEMADEN_MANUAL, DIR_PARQUET_OBSERVACOES

SCHEMA_CEMADEN_PARQUET = {
    "timestamp_utc": pl.Datetime("us", "UTC"),
    "cod_estacao": pl.String,
    "uf": pl.String,
    "municipio": pl.String,
    "nome_estacao": pl.String,
    "latitude": pl.Float64,
    "longitude": pl.Float64,
    "chuva_mm": pl.Float32,
}


def _parsear_float(valor: str, exigir_nao_negativo: bool = False) -> float | None:
    limpo = valor.strip().replace(",", ".")
    if not limpo:
        return None
    try:
        v = float(limpo)
    except ValueError:
        return None
    if exigir_nao_negativo and v < 0.0:
        return None
    return v


def _parsear_datahora_cemaden(texto: str) -> datetime | None:
    limpo = texto.strip().replace("T", " ").replace("Z", "")
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.strptime(limpo, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def _iterar_textos_csv(origem: Path) -> list[str]:
    textos: list[str] = []
    for arq in sorted(origem.iterdir()):
        sufixo = arq.suffix.lower()
        if sufixo == ".csv":
            textos.append(arq.read_text(encoding="utf-8-sig", errors="replace"))
        elif sufixo == ".zip":
            with zipfile.ZipFile(arq, "r") as zf:
                for nome in sorted(zf.namelist()):
                    if nome.lower().endswith(".csv"):
                        textos.append(zf.read(nome).decode("utf-8-sig", errors="replace"))
    return textos


def ingerir_csvs_manuais_cemaden(
    dir_entrada: Path | None = None,
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
) -> dict[str, object]:
    """Lê todos os `.csv` e `.zip` em `dados/brutos/cemaden_manual/` e grava Parquet particionado."""
    origem = dir_entrada or DIR_BRUTOS_CEMADEN_MANUAL
    destino_base = dir_saida or (DIR_PARQUET_OBSERVACOES / "cemaden")
    origem.mkdir(parents=True, exist_ok=True)
    destino_base.mkdir(parents=True, exist_ok=True)

    textos_csv = _iterar_textos_csv(origem)
    if not textos_csv:
        return {
            "fonte": "cemaden_manual",
            "status": "aguardando_csvs_manuais",
            "pasta_esperada": str(origem),
            "arquivos_encontrados": 0,
        }

    grupos: dict[tuple[int, int, str], list[tuple]] = defaultdict(list)

    for texto in textos_csv:
        amostra = texto[:2048]
        sep = ";" if amostra.count(";") >= amostra.count(",") else ","
        leitor = csv.DictReader(texto.splitlines(), delimiter=sep)
        if not leitor.fieldnames:
            continue
        mapa_cols = {c.strip().lower(): c for c in leitor.fieldnames}

        col_uf = mapa_cols.get("uf")
        col_cod = mapa_cols.get("codestacao") or mapa_cols.get("codigo")
        col_nome = mapa_cols.get("nomeestacao") or mapa_cols.get("estacao")
        col_mun = mapa_cols.get("municipio") or mapa_cols.get("cidade")
        col_lat = mapa_cols.get("latitude")
        col_lon = mapa_cols.get("longitude")
        col_dt = mapa_cols.get("datahora") or mapa_cols.get("data_hora") or mapa_cols.get("datahora_utc")
        col_val = mapa_cols.get("valormedida") or mapa_cols.get("valor")

        if not col_cod or not col_dt or not col_val:
            continue

        for linha in leitor:
            dt = _parsear_datahora_cemaden(linha.get(col_dt, ""))
            val = _parsear_float(linha.get(col_val, ""), exigir_nao_negativo=True)
            if dt is None or val is None:
                continue
            uf = (linha.get(col_uf, "") if col_uf else "").strip().upper() or "XX"
            cod = linha.get(col_cod, "").strip()
            nome = (linha.get(col_nome, "") if col_nome else "").strip()
            mun = (linha.get(col_mun, "") if col_mun else "").strip()
            lat = _parsear_float(linha.get(col_lat, "")) if col_lat else None
            lon = _parsear_float(linha.get(col_lon, "")) if col_lon else None
            grupos[(dt.year, dt.month, uf)].append((dt, cod, uf, mun, nome, lat, lon, val))

    particoes = 0
    total_linhas = 0
    for (ano, mes, uf), linhas in sorted(grupos.items()):
        pasta = destino_base / f"ano={ano:04d}" / f"mes={mes:02d}" / f"uf={uf}"
        destino = pasta / "dados.parquet"
        if not sobrescrever and destino.exists():
            continue
        pasta.mkdir(parents=True, exist_ok=True)
        df = (
            pl.DataFrame(linhas, schema=SCHEMA_CEMADEN_PARQUET, orient="row")
            .unique(subset=["cod_estacao", "timestamp_utc"], keep="last")
            .sort(["cod_estacao", "timestamp_utc"])
        )
        tmp = pasta / "dados.parquet.tmp"
        df.write_parquet(tmp, compression="zstd", compression_level=5)
        tmp.replace(destino)
        particoes += 1
        total_linhas += df.height

    return {
        "fonte": "cemaden_manual",
        "status": "ok",
        "arquivos_encontrados": len(textos_csv),
        "particoes_gravadas": particoes,
        "total_linhas": total_linhas,
    }
