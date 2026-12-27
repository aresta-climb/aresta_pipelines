# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Leitura do catálogo público de picos de escalada (`indice.binarypb`).

Decodifica diretamente o wire-format Protobuf de `aresta.Indice` / `aresta.ResumoCroqui`
(`coordenada.latitude` e `coordenada.longitude` em `sint32` ZigZag × 1e-7 graus),
mantendo o módulo autossuficiente e desacoplado de outros repositórios.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx
import polars as pl

from aresta_pipelines.configuracao import DIR_BRUTOS_CATALOGOS, URL_INDICE_PICOS

_MAPA_NOME_UF: dict[str, str] = {
    "ACRE": "AC", "ALAGOAS": "AL", "AMAPA": "AP", "AMAPÁ": "AP", "AMAZONAS": "AM",
    "BAHIA": "BA", "CEARA": "CE", "CEARÁ": "CE", "DISTRITO FEDERAL": "DF",
    "ESPIRITO SANTO": "ES", "ESPÍRITO SANTO": "ES", "GOIAS": "GO", "GOIÁS": "GO",
    "MARANHAO": "MA", "MARANHÃO": "MA", "MATO GROSSO": "MT", "MATO GROSSO DO SUL": "MS",
    "MINAS GERAIS": "MG", "PARA": "PA", "PARÁ": "PA", "PARAIBA": "PB", "PARAÍBA": "PB",
    "PARANA": "PR", "PARANÁ": "PR", "PERNAMBUCO": "PE", "PIAUI": "PI", "PIAUÍ": "PI",
    "RIO DE JANEIRO": "RJ", "RIO GRANDE DO NORTE": "RN", "RIO GRANDE DO SUL": "RS",
    "RONDONIA": "RO", "RONDÔNIA": "RO", "RORAIMA": "RR", "SANTA CATARINA": "SC",
    "SAO PAULO": "SP", "SÃO PAULO": "SP", "SERGIPE": "SE", "TOCANTINS": "TO",
}

SCHEMA_PONTOS_BASE = {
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
}


@dataclass(frozen=True)
class PicoPublico:
    """Registro de um pico/croqui público do catálogo do Aresta Climb."""

    ponto_id: str
    croqui_id: str
    nome: str
    cidade: str
    uf: str
    latitude: float
    longitude: float


def normalizar_uf(bruto: str) -> str:
    """Converte sigla ou nome por extenso de estado brasileiro na sigla canônica de 2 letras."""
    limpo = bruto.strip().upper()
    if len(limpo) == 2:
        return limpo
    return _MAPA_NOME_UF.get(limpo, limpo)


def _ler_varint(buf: bytes, pos: int) -> tuple[int, int]:
    resultado = 0
    deslocamento = 0
    while True:
        b = buf[pos]
        pos += 1
        resultado |= (b & 0x7F) << deslocamento
        if not (b & 0x80):
            return resultado, pos
        deslocamento += 7


def _zigzag_para_int(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _iterar_campos_wire(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        chave, pos = _ler_varint(buf, pos)
        numero_campo = chave >> 3
        tipo_wire = chave & 0x07
        if tipo_wire == 0:
            valor, pos = _ler_varint(buf, pos)
            yield numero_campo, tipo_wire, valor
        elif tipo_wire == 1:
            valor = buf[pos : pos + 8]
            pos += 8
            yield numero_campo, tipo_wire, valor
        elif tipo_wire == 2:
            tamanho, pos = _ler_varint(buf, pos)
            valor = buf[pos : pos + tamanho]
            pos += tamanho
            yield numero_campo, tipo_wire, valor
        elif tipo_wire == 5:
            valor = buf[pos : pos + 4]
            pos += 4
            yield numero_campo, tipo_wire, valor
        else:
            raise ValueError(f"Tipo wire Protobuf não suportado: {tipo_wire}")


def _decodificar_coordenada(buf: bytes) -> tuple[float, float] | None:
    lat_e7: int | None = None
    lon_e7: int | None = None
    for campo, tipo, valor in _iterar_campos_wire(buf):
        if tipo == 0 and campo == 1:
            lat_e7 = _zigzag_para_int(int(valor))
        elif tipo == 0 and campo == 2:
            lon_e7 = _zigzag_para_int(int(valor))
    if lat_e7 is None or lon_e7 is None:
        return None
    return lat_e7 / 1e7, lon_e7 / 1e7


def decodificar_indice_binarypb(conteudo: bytes) -> list[PicoPublico]:
    """Decodifica a lista de croquis públicos a partir dos bytes de `indice.binarypb`."""
    picos: list[PicoPublico] = []
    for campo, tipo, valor in _iterar_campos_wire(conteudo):
        if campo != 2 or tipo != 2:
            continue
        croqui_id = ""
        nome = ""
        cidade = ""
        uf = ""
        coord: tuple[float, float] | None = None
        for c_sub, t_sub, v_sub in _iterar_campos_wire(valor):
            if t_sub == 2 and c_sub == 1:
                croqui_id = v_sub.decode("utf-8")
            elif t_sub == 2 and c_sub == 2:
                nome = v_sub.decode("utf-8")
            elif t_sub == 2 and c_sub == 14:
                cidade = v_sub.decode("utf-8")
            elif t_sub == 2 and c_sub == 15:
                uf = normalizar_uf(v_sub.decode("utf-8"))
            elif t_sub == 2 and c_sub == 10:
                coord = _decodificar_coordenada(v_sub)
        if croqui_id and coord is not None:
            picos.append(
                PicoPublico(
                    ponto_id=f"pico:{croqui_id}",
                    croqui_id=croqui_id,
                    nome=nome,
                    cidade=cidade,
                    uf=uf,
                    latitude=coord[0],
                    longitude=coord[1],
                )
            )
    picos.sort(key=lambda p: p.ponto_id)
    return picos


def carregar_picos_publicos(
    caminho_cache: Path | None = None,
    forcar_download: bool = False,
    url_indice: str = URL_INDICE_PICOS,
) -> pl.DataFrame:
    """Garante o cache local de `indice.binarypb` e retorna DataFrame com os picos públicos."""
    destino = caminho_cache or (DIR_BRUTOS_CATALOGOS / "indice.binarypb")
    destino.parent.mkdir(parents=True, exist_ok=True)
    if forcar_download or not destino.exists() or destino.stat().st_size == 0:
        with httpx.Client(timeout=30.0, follow_redirects=True) as cliente:
            resp = cliente.get(url_indice)
            resp.raise_for_status()
            destino.write_bytes(resp.content)
    picos = decodificar_indice_binarypb(destino.read_bytes())
    return pl.DataFrame(
        {
            "ponto_id": [p.ponto_id for p in picos],
            "origem": ["pico"] * len(picos),
            "codigo_origem": [p.croqui_id for p in picos],
            "nome": [p.nome for p in picos],
            "municipio": [p.cidade for p in picos],
            "uf": [p.uf for p in picos],
            "latitude": [p.latitude for p in picos],
            "longitude": [p.longitude for p in picos],
            "altitude_m": [None] * len(picos),
            "ativo": [True] * len(picos),
        },
        schema=SCHEMA_PONTOS_BASE,
    )
