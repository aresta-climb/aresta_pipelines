# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Leitura do cadastro oficial de estações do CEMADEN (`311_24.json`, endpoint público sem CAPTCHA)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import polars as pl

from aresta_pipelines.configuracao import DIR_BRUTOS_CATALOGOS, URL_CEMADEN_CADASTRO_JSONP
from aresta_pipelines.malha.cadastro_picos import SCHEMA_PONTOS_BASE

SCHEMA_CEMADEN = {
    **SCHEMA_PONTOS_BASE,
    "tipo_estacao": pl.String,
    "id_estacao_cemaden": pl.Int64,
}


def garantir_cadastro_cemaden(
    caminho_cache: Path | None = None,
    forcar_download: bool = False,
    url_cadastro: str = URL_CEMADEN_CADASTRO_JSONP,
) -> Path:
    """Baixa o JSONP público `311_24.json` do CEMADEN caso não exista em cache local."""
    destino = caminho_cache or (DIR_BRUTOS_CATALOGOS / "cemaden_311_24.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    if forcar_download or not destino.exists() or destino.stat().st_size == 0:
        with httpx.Client(
            timeout=30.0,
            headers={"User-Agent": "ArestaPipelines/0.1"},
        ) as cliente:
            resp = cliente.get(url_cadastro)
            resp.raise_for_status()
            destino.write_bytes(resp.content)
    return destino


def carregar_estacoes_cemaden(
    caminho_cache: Path | None = None,
    apenas_ativas: bool = True,
    url_cadastro: str = URL_CEMADEN_CADASTRO_JSONP,
) -> pl.DataFrame:
    """Carrega estações do CEMADEN válidas no território brasileiro.

    Quando `apenas_ativas=True`, seleciona estações com leitura recente (`acumulado is not None`).
    """
    arq = garantir_cadastro_cemaden(caminho_cache=caminho_cache, url_cadastro=url_cadastro)
    bruto = arq.read_text(encoding="utf-8", errors="replace").strip()
    inicio = bruto.index("[")
    fim = bruto.rindex("]") + 1
    payload = json.loads(bruto[inicio:fim])
    estacoes_raw = payload[0]["estacao"]

    registros: list[dict[str, object]] = []
    for item in estacoes_raw:
        id_est = item.get("idestacao")
        lat_raw = item.get("latitude")
        lon_raw = item.get("longitude")
        if id_est is None or lat_raw is None or lon_raw is None:
            continue
        try:
            lat = float(lat_raw)
            lon = float(lon_raw)
        except (TypeError, ValueError):
            continue
        if not (-35.0 <= lat <= 6.5 and -75.0 <= lon <= -32.0):
            continue
        ativa = item.get("acumulado") is not None
        if apenas_ativas and not ativa:
            continue
        registros.append(
            {
                "ponto_id": f"cemaden:{int(id_est)}",
                "origem": "cemaden",
                "codigo_origem": str(item.get("codestacao") or id_est).strip(),
                "nome": str(item.get("nomeestacao") or "").strip(),
                "municipio": str(item.get("cidade") or "").strip(),
                "uf": str(item.get("uf") or "").strip().upper(),
                "latitude": lat,
                "longitude": lon,
                "altitude_m": None,
                "ativo": ativa,
                "tipo_estacao": str(item.get("tipoestacao") or "").strip(),
                "id_estacao_cemaden": int(id_est),
            }
        )

    df = pl.DataFrame(registros, schema=SCHEMA_CEMADEN)
    return df.unique(subset=["ponto_id"], keep="first").sort("ponto_id")
