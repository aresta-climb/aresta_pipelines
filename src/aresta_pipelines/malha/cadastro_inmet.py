# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Leitura do cadastro de estações automáticas do INMET a partir de `2026.zip`."""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx
import polars as pl

from aresta_pipelines.configuracao import DIR_BRUTOS_INMET, URL_INMET_2026_ZIP


def _parsear_float_ptbr(texto: str) -> float | None:
    limpo = texto.strip().replace(",", ".")
    if not limpo:
        return None
    try:
        return float(limpo)
    except ValueError:
        return None


def garantir_zip_inmet(
    caminho_zip: Path | None = None,
    forcar_download: bool = False,
) -> Path:
    """Baixa `2026.zip` do portal INMET de forma idempotente caso ainda não exista localmente."""
    if caminho_zip is not None and not forcar_download and caminho_zip.exists():
        return caminho_zip
    destino = caminho_zip or (DIR_BRUTOS_INMET / "2026.zip")
    destino.parent.mkdir(parents=True, exist_ok=True)
    if forcar_download or not destino.exists() or destino.stat().st_size < 1_000_000:
        temp = destino.with_suffix(".zip.part")
        with httpx.Client(
            timeout=180.0,
            follow_redirects=True,
            headers={"User-Agent": "ArestaPipelines/0.1"},
        ) as cliente, cliente.stream("GET", URL_INMET_2026_ZIP) as resp:
            resp.raise_for_status()
            with open(temp, "wb") as arq:
                arq.writelines(resp.iter_bytes(chunk_size=512 * 1024))
        temp.replace(destino)
    return destino


def extrair_cadastro_estacoes_inmet(caminho_zip: Path | None = None) -> pl.DataFrame:
    """Extrai metadados (código WMO, UF, nome, lat, lon, altitude) de 100% dos CSVs de `2026.zip`.

    Também verifica se a estação reportou ao menos 1 leitura de temperatura ou chuva no período
    setembro–dezembro de 2026 (`ativa_recorte_a`), mantendo todas as estações válidas no cadastro.
    """
    arq_zip = garantir_zip_inmet(caminho_zip)
    registros: list[dict[str, object]] = []

    with zipfile.ZipFile(arq_zip, "r") as zf:
        nomes_csv = sorted(n for n in zf.namelist() if n.upper().endswith(".CSV"))
        for nome_csv in nomes_csv:
            with zf.open(nome_csv, "r") as f:
                meta: dict[str, str] = {}
                for _ in range(8):
                    linha = f.readline().decode("latin-1", errors="replace").strip()
                    if ";" in linha:
                        chave, valor = linha.split(";", 1)
                        meta[chave.strip().upper()] = valor.strip()
                # Pula cabeçalho de colunas (linha 9)
                f.readline()

                possui_dado_recorte = False
                for raw in f:
                    linha = raw.decode("latin-1", errors="replace")
                    if not (linha.startswith("2026/09") or linha.startswith("2026/10") or linha.startswith("2026/11") or linha.startswith("2026/12")):
                        continue
                    partes = linha.split(";")
                    # Índice 2 = precipitação, índice 7 = temperatura do ar
                    if len(partes) > 7 and (partes[2].strip() != "" or partes[7].strip() != ""):
                        possui_dado_recorte = True
                        break

                codigo = meta.get("CODIGO (WMO):", "").strip().upper()
                uf = meta.get("UF:", "").strip().upper()
                estacao = meta.get("ESTACAO:", "").strip()
                lat = _parsear_float_ptbr(meta.get("LATITUDE:", ""))
                lon = _parsear_float_ptbr(meta.get("LONGITUDE:", ""))
                alt = _parsear_float_ptbr(meta.get("ALTITUDE:", ""))
                if not codigo or lat is None or lon is None:
                    continue
                if not (-35.0 <= lat <= 6.5 and -75.0 <= lon <= -32.0):
                    continue
                registros.append(
                    {
                        "ponto_id": f"inmet:{codigo}",
                        "origem": "inmet",
                        "codigo_origem": codigo,
                        "nome": estacao,
                        "municipio": estacao,
                        "uf": uf,
                        "latitude": lat,
                        "longitude": lon,
                        "altitude_m": alt,
                        "ativo": possui_dado_recorte,
                    }
                )

    df = pl.DataFrame(
        registros,
        schema={
            "ponto_id": pl.String,
            "origem": pl.String,
            "codigo_origem": pl.String,
            "nome": pl.String,
            "municipio": pl.String,
            "uf": pl.String,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "altitude_m": pl.Float64,
            "ativo": pl.Boolean,
        },
    )
    return df.unique(subset=["ponto_id"], keep="first").sort("ponto_id")
