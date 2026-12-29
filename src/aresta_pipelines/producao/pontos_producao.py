# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Carregamento em runtime de picos públicos e pontos privados de calibração com isolamento estrito.

Regra inegociável de privacidade (`AGENTS.md` / PEA-0040):
- Picos públicos vêm exclusivamente de `https://serving.arestaclimb.com/v4/indice.binarypb`.
- Pontos privados (`public.pontos_calibracao_privados`, sob RLS) são carregados em memória
  via chave secreta moderna `SUPABASE_SECRET_KEY` (`sb_secret_*`, enviada apenas no header
  `apikey` conforme o contrato PostgREST/Envoy do Supabase) apenas em runtime, nunca versionados,
  nunca logados e gravados exclusivamente sob `v2/calibracao/...` sem duplicar células já cobertas
  por picos públicos.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx
import numpy as np

from aresta_pipelines.configuracao import URL_INDICE_PICOS
from aresta_pipelines.malha.cadastro_picos import decodificar_indice_binarypb


@dataclass(frozen=True)
class PontoProducao:
    """Coordenada mínima em memória (sem rótulo sensível) usada para deduplicação de grade."""

    escopo: str  # "publico" | "calibracao"
    latitude: float
    longitude: float


@dataclass(frozen=True)
class CelulaProducao:
    """Célula deduplicada na grade nativa de um modelo de previsão."""

    celula_id: str
    escopo: str  # "publico" | "calibracao"
    idx_y: int
    idx_x: int
    latitude: float
    longitude: float


def carregar_picos_publicos_http(
    url_indice: str = URL_INDICE_PICOS,
    timeout_s: float = 30.0,
) -> list[PontoProducao]:
    """Baixa `indice.binarypb` e retorna todos os picos públicos como `PontoProducao`."""
    with httpx.Client(timeout=timeout_s) as cli:
        resp = cli.get(url_indice)
        resp.raise_for_status()
    picos = decodificar_indice_binarypb(resp.content)
    return [
        PontoProducao(escopo="publico", latitude=p.latitude, longitude=p.longitude)
        for p in picos
    ]


def carregar_pontos_calibracao_supabase(
    supabase_url: str | None,
    supabase_secret_key: str | None,
    timeout_s: float = 30.0,
) -> list[PontoProducao]:
    """Lê `public.pontos_calibracao_privados` ativos via PostgREST usando `SUPABASE_SECRET_KEY` (`apikey`)."""
    url_base = (supabase_url or "").strip().rstrip("/")
    chave = (supabase_secret_key or "").strip()
    if not url_base or not chave:
        return []

    url = (
        f"{url_base}/rest/v1/pontos_calibracao_privados"
        "?select=latitude,longitude&ativo=eq.true&limit=2000"
    )
    with httpx.Client(timeout=timeout_s) as cli:
        resp = cli.get(
            url,
            headers={"apikey": chave},
        )
        resp.raise_for_status()
        linhas = resp.json()

    saida: list[PontoProducao] = []
    for item in linhas:
        lat = item.get("latitude")
        lon = item.get("longitude")
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            saida.append(
                PontoProducao(escopo="calibracao", latitude=float(lat), longitude=float(lon))
            )
    return saida


def deduplicar_celulas_grade_regular(
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    passo_graus: float,
    ny: int,
    nx: int,
    lat_norte_para_sul: bool = False,
) -> tuple[list[CelulaProducao], list[CelulaProducao]]:
    """Deduplica pontos em grade regular separando estritamente células `publico` vs `calibracao`."""
    passo_lat = 180.0 / (ny - 1) if ny > 1 else passo_graus
    passo_lon = 360.0 / nx

    def _mapear(p: PontoProducao) -> tuple[int, int, float, float]:
        if lat_norte_para_sul:
            iy = int(np.clip(round((90.0 - p.latitude) / passo_lat), 0, ny - 1))
            lat_c = round(90.0 - iy * passo_lat, 4)
        else:
            iy = int(np.clip(round((p.latitude + 90.0) / passo_lat), 0, ny - 1))
            lat_c = round(-90.0 + iy * passo_lat, 4)
        ix = int(round((p.longitude + 180.0) / passo_lon)) % nx
        lon_c = round(-180.0 + ix * passo_lon, 4)
        return iy, ix, lat_c, lon_c

    vistas_pub: dict[tuple[int, int], CelulaProducao] = {}
    for p in pontos_publicos:
        iy, ix, lat_c, lon_c = _mapear(p)
        vistas_pub[(iy, ix)] = CelulaProducao(
            celula_id=f"g{passo_graus:g}:{lat_c:.4f},{lon_c:.4f}",
            escopo="publico",
            idx_y=iy,
            idx_x=ix,
            latitude=lat_c,
            longitude=lon_c,
        )

    vistas_cal: dict[tuple[int, int], CelulaProducao] = {}
    for p in pontos_calibracao:
        iy, ix, lat_c, lon_c = _mapear(p)
        if (iy, ix) in vistas_pub:
            continue  # Nunca duplica célula já coberta pelo escopo público
        vistas_cal[(iy, ix)] = CelulaProducao(
            celula_id=f"g{passo_graus:g}:{lat_c:.4f},{lon_c:.4f}",
            escopo="calibracao",
            idx_y=iy,
            idx_x=ix,
            latitude=lat_c,
            longitude=lon_c,
        )

    pub_ord = sorted(vistas_pub.values(), key=lambda c: (c.idx_y, c.idx_x))
    cal_ord = sorted(vistas_cal.values(), key=lambda c: (c.idx_y, c.idx_x))
    return pub_ord, cal_ord
