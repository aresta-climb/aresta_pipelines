# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Mapeamento exato entre coordenadas geográficas (lat, lon) e índices de grade nativa.

Reproduz com fidelidade bit-a-bit as fórmulas oficiais do Open-Meteo (`RegularGrid.swift`,
`GaussianGrid.swift` O1280 e `coordinates.om` icosaédrico do DWD ICON) e a grade global
`0,10°` do Google DeepMind WeatherNext 3 / PARDIG-NRT.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from omfiles import OmFileReader
from scipy.spatial import cKDTree

from aresta_pipelines.configuracao import DIR_BRUTOS_GRADES, URL_OPENMETEO_S3

_RE_BBOX = re.compile(
    r"BBOX\[([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?)\]"
)


def distancia_haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula a distância ortodrômica em quilômetros entre dois pontos WGS 84."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


@dataclass(frozen=True)
class CelulaMapeada:
    """Resultado do mapeamento de uma coordenada para o índice nativo da grade."""

    celula_id: str
    idx_y: int  # Em grades 1D (O1280, ICON), vale 0
    idx_x: int  # Em grades 1D (O1280, ICON), é o índice linear do ponto
    lat_celula: float
    lon_celula: float
    distancia_km: float


class GradeRegularWgs84:
    """Grade regular latitude-longitude compatível com `RegularGrid.swift` do Open-Meteo."""

    def __init__(self, ny: int, nx: int, lat_min: float, lon_min: float, lat_max: float, lon_max: float):
        self.ny = ny
        self.nx = nx
        self.lat_min = lat_min
        self.lon_min = lon_min
        self.dy = (lat_max - lat_min) / (ny - 1)
        self.dx = (lon_max - lon_min) / (nx - 1)

    @classmethod
    def a_partir_de_meta_e_shape(cls, crs_wkt: str, shape: tuple[int, ...]) -> GradeRegularWgs84:
        """Constrói a grade a partir do `crs_wkt` do `meta.json` e do shape `(ny, nx, n_t)` do `.om`."""
        m = _RE_BBOX.search(crs_wkt)
        if not m:
            raise ValueError(f"BBOX não encontrado em crs_wkt: {crs_wkt[:160]}")
        lat_min, lon_min, lat_max, lon_max = (float(g) for g in m.groups())
        ny, nx = int(shape[0]), int(shape[1])
        return cls(ny=ny, nx=nx, lat_min=lat_min, lon_min=lon_min, lat_max=lat_max, lon_max=lon_max)

    def mapear(self, lat: float, lon: float) -> CelulaMapeada:
        """Retorna o índice `(y, x)` mais próximo na grade regular."""
        x = int(round((lon - self.lon_min) / self.dx))
        y = int(round((lat - self.lat_min) / self.dy))
        if self.nx * self.dx >= 359.0:
            x = 0 if x == -1 else (self.nx - 1 if x in (self.nx, self.nx + 1) else x)
        if self.ny * self.dy >= 179.0:
            y = 0 if y == -1 else (self.ny - 1 if y == self.ny else y)
        if not (0 <= y < self.ny and 0 <= x < self.nx):
            raise ValueError(f"Coordenada ({lat}, {lon}) fora da grade RegularGrid ({self.ny}x{self.nx})")
        lat_c = self.lat_min + y * self.dy
        lon_c = self.lon_min + x * self.dx
        return CelulaMapeada(
            celula_id=f"y{y}_x{x}",
            idx_y=y,
            idx_x=x,
            lat_celula=round(lat_c, 6),
            lon_celula=round(lon_c, 6),
            distancia_km=round(distancia_haversine_km(lat, lon, lat_c, lon_c), 3),
        )


class GradeGaussianaO1280:
    """Grade reduzida Gaussiana O1280 (ECMWF IFS 9 km, 6.599.680 pontos), espelhando `GaussianGrid.swift`."""

    LATITUDE_LINES = 1280
    TOTAL_PONTOS = 4 * LATITUDE_LINES * (LATITUDE_LINES + 9)  # 6_599_680

    @classmethod
    def nx_de_y(cls, y: int) -> int:
        if y < cls.LATITUDE_LINES:
            return 20 + y * 4
        return (2 * cls.LATITUDE_LINES - y - 1) * 4 + 20

    @classmethod
    def integral_de_y(cls, y: int) -> int:
        if y < cls.LATITUDE_LINES:
            return 2 * y * y + 18 * y
        k = 2 * cls.LATITUDE_LINES - y
        return cls.TOTAL_PONTOS - (2 * k * k + 18 * k)

    @classmethod
    def coordenadas_de_indice(cls, y: int, x: int) -> tuple[float, float]:
        dy = 180.0 / (2 * cls.LATITUDE_LINES + 0.5)
        nx = cls.nx_de_y(y)
        dx = 360.0 / nx
        lat = (cls.LATITUDE_LINES - y - 1) * dy + dy / 2.0
        lon = x * dx
        if lon >= 180.0:
            lon -= 360.0
        return lat, lon

    def mapear(self, lat: float, lon: float) -> CelulaMapeada:
        """Retorna o índice linear `gridpoint` mais próximo na malha O1280."""
        lat_lines = self.LATITUDE_LINES
        dy = 180.0 / (2 * lat_lines + 0.5)
        y = max(0, min(2 * lat_lines - 2, int(lat_lines - 1 - ((lat - dy / 2.0) / dy))))
        y_u = y + 1

        nx = self.nx_de_y(y)
        nx_u = self.nx_de_y(y_u)
        dx = 360.0 / nx
        dx_u = 360.0 / nx_u

        x = int(round(lon / dx))
        x_u = int(round(lon / dx_u))

        p_lat = (lat_lines - y - 1) * dy + dy / 2.0
        p_lon = x * dx
        p_lat_u = (lat_lines - y_u - 1) * dy + dy / 2.0
        p_lon_u = x_u * dx_u

        d1 = (p_lat - lat) ** 2 + (p_lon - lon) ** 2
        d2 = (p_lat_u - lat) ** 2 + (p_lon_u - lon) ** 2

        if d1 < d2:
            y_esc, x_esc = y, (x + nx) % nx
        else:
            y_esc, x_esc = y_u, (x_u + nx_u) % nx_u

        gidx = self.integral_de_y(y_esc) + x_esc
        lat_c, lon_c = self.coordenadas_de_indice(y_esc, x_esc)
        return CelulaMapeada(
            celula_id=f"o1280_{gidx}",
            idx_y=0,
            idx_x=gidx,
            lat_celula=round(lat_c, 6),
            lon_celula=round(lon_c, 6),
            distancia_km=round(distancia_haversine_km(lat, lon, lat_c, lon_c), 3),
        )


def _latlon_para_xyz_esfera(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    cos_lat = np.cos(lat_r)
    return np.column_stack([cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)])


class GradeIcosaedricaIcon:
    """Grade icosaédrica nativa do DWD ICON / AICON Global (2.949.120 células) via `coordinates.om`."""

    URL_COORDINATES_OM = f"{URL_OPENMETEO_S3}/data/dwd_icon_global_native/static/coordinates.om"

    def __init__(self, caminho_coordinates_om: Path | None = None):
        caminho = caminho_coordinates_om or (DIR_BRUTOS_GRADES / "dwd_icon_coordinates.om")
        caminho.parent.mkdir(parents=True, exist_ok=True)
        if not caminho.exists() or caminho.stat().st_size < 1_000_000:
            with httpx.Client(timeout=120.0) as cliente:
                resp = cliente.get(self.URL_COORDINATES_OM)
                resp.raise_for_status()
                caminho.write_bytes(resp.content)

        with OmFileReader.from_path(str(caminho)) as r:
            lats = r.get_child_by_name("lat")[0, :]
            lons = r.get_child_by_name("lon")[0, :]

        # Recorte América do Sul / Brasil com folga de 2° para construir KDTree instantaneamente
        mascara = (lats >= -36.0) & (lats <= 8.0) & (lons >= -76.0) & (lons <= -32.0)
        self._indices_globais = np.nonzero(mascara)[0]
        self._lats = lats[self._indices_globais].astype(np.float64)
        self._lons = lons[self._indices_globais].astype(np.float64)
        self._arvore = cKDTree(_latlon_para_xyz_esfera(self._lats, self._lons))

    def mapear(self, lat: float, lon: float) -> CelulaMapeada:
        """Encontra a célula triangular nativa mais próxima na esfera unitária."""
        xyz = _latlon_para_xyz_esfera(np.array([lat]), np.array([lon]))[0]
        _, pos = self._arvore.query(xyz)
        gidx = int(self._indices_globais[pos])
        lat_c = float(self._lats[pos])
        lon_c = float(self._lons[pos])
        return CelulaMapeada(
            celula_id=f"icon_{gidx}",
            idx_y=0,
            idx_x=gidx,
            lat_celula=round(lat_c, 6),
            lon_celula=round(lon_c, 6),
            distancia_km=round(distancia_haversine_km(lat, lon, lat_c, lon_c), 3),
        )


class GradeWeatherNext0p1:
    """Grade global 0,10° do Google DeepMind WeatherNext 3 e PARDIG-NRT (`lat -90..90`, `lon 0..359.9`)."""

    TOTAL_LATS = 1801
    TOTAL_LONS = 3600

    def mapear(self, lat: float, lon: float) -> CelulaMapeada:
        """Retorna os índices `(idx_lat, idx_lon)` na grade 0,10° (`lon` em `[0, 360)`)."""
        idx_lat = max(0, min(self.TOTAL_LATS - 1, int(round((lat + 90.0) * 10.0))))
        lon_360 = ((lon % 360.0) + 360.0) % 360.0
        idx_lon = int(round(lon_360 * 10.0)) % self.TOTAL_LONS
        lat_c = round(-90.0 + idx_lat * 0.1, 4)
        lon_c_360 = round(idx_lon * 0.1, 4)
        lon_c = round(lon_c_360 - 360.0 if lon_c_360 >= 180.0 else lon_c_360, 4)
        return CelulaMapeada(
            celula_id=f"g0.1:{lat_c:.3f},{lon_c:.3f}",
            idx_y=idx_lat,
            idx_x=idx_lon,
            lat_celula=lat_c,
            lon_celula=lon_c,
            distancia_km=round(distancia_haversine_km(lat, lon, lat_c, lon_c), 3),
        )


def baixar_hsurf_modelo(modelo_id: str) -> Path | None:
    """Baixa e mantém em cache local `data/{modelo_id}/static/HSURF.om` quando disponível."""
    # dwd_aicon_global_native compartilha a mesma grade e topografia de dwd_icon_global_native
    modelo_alvo = "dwd_icon_global_native" if modelo_id == "dwd_aicon_global_native" else modelo_id
    destino = DIR_BRUTOS_GRADES / f"{modelo_alvo}_HSURF.om"
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.stat().st_size > 100:
        return destino
    url = f"{URL_OPENMETEO_S3}/data/{modelo_alvo}/static/HSURF.om"
    transporte = httpx.HTTPTransport(retries=3)
    with httpx.Client(timeout=60.0, transport=transporte) as cliente:
        for tentativa in range(4):
            try:
                resp = cliente.get(url)
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                destino.write_bytes(resp.content)
                return destino
            except httpx.HTTPError:
                if tentativa == 3:
                    raise
    return destino


def ler_altitudes_hsurf(
    modelo_id: str,
    indices_y: list[int],
    indices_x: list[int],
    grade_1d: bool,
) -> list[float | None]:
    """Extrai `altitude_modelo_m` de `HSURF.om` para cada célula mapeada (`-999` vira `None`/mar)."""
    caminho = baixar_hsurf_modelo(modelo_id)
    if caminho is None:
        return [None] * len(indices_x)
    with OmFileReader.from_path(str(caminho)) as r:
        arr = r[:]
    altitudes: list[float | None] = []
    for y, x in zip(indices_y, indices_x, strict=True):
        val = float(arr[0, x]) if grade_1d else float(arr[y, x])
        if not math.isfinite(val) or val <= -900.0:
            altitudes.append(None)
        else:
            altitudes.append(round(val, 1))
    return altitudes
