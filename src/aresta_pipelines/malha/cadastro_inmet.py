# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Leitura do cadastro de estações automáticas do INMET a partir de `2026.zip`."""

from __future__ import annotations

import zipfile
from pathlib import Path

import httpx
import polars as pl

from aresta_pipelines.configuracao import DIR_BRUTOS_INMET, URL_INMET_2026_ZIP
from aresta_pipelines.malha.cadastro_picos import SCHEMA_PONTOS_BASE

_PREFIXOS_RECORTE = ("2026/09", "2026/10", "2026/11", "2026/12")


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
    url_zip: str = URL_INMET_2026_ZIP,
) -> Path:
    """Baixa `2026.zip` do portal INMET de forma idempotente e atômica."""
    destino = caminho_zip or (DIR_BRUTOS_INMET / "2026.zip")
    destino.parent.mkdir(parents=True, exist_ok=True)
    if forcar_download or not destino.exists() or destino.stat().st_size == 0:
        temp = destino.with_suffix(".zip.part")
        with httpx.Client(
            timeout=180.0,
            follow_redirects=True,
            headers={"User-Agent": "ArestaPipelines/0.1"},
        ) as cliente, cliente.stream("GET", url_zip) as resp:
            resp.raise_for_status()
            with open(temp, "wb") as arq:
                for pedaco in resp.iter_bytes(chunk_size=512 * 1024):
                    arq.write(pedaco)
        temp.replace(destino)
    return destino


def extrair_cadastro_estacoes_inmet(
    caminho_zip: Path | None = None,
    apenas_ativas: bool = True,
    url_zip: str = URL_INMET_2026_ZIP,
) -> pl.DataFrame:
    """Extrai metadados das estações automáticas presentes em `2026.zip`.

    Quando `apenas_ativas=True`, retorna apenas as estações que reportaram ao menos uma leitura
    de chuva ou temperatura no período setembro–dezembro de 2026.
    """
    arq_zip = garantir_zip_inmet(caminho_zip=caminho_zip, url_zip=url_zip)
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
                f.readline()  # cabeçalho das colunas

                possui_dado_recorte = False
                for raw in f:
                    linha = raw.decode("latin-1", errors="replace")
                    if not linha.startswith(_PREFIXOS_RECORTE):
                        continue
                    partes = linha.split(";")
                    if len(partes) > 7 and (partes[2].strip() or partes[7].strip()):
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
                if apenas_ativas and not possui_dado_recorte:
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

    df = pl.DataFrame(registros, schema=SCHEMA_PONTOS_BASE)
    return df.unique(subset=["ponto_id"], keep="first").sort("ponto_id")
