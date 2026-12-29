# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor contínuo de produção do satélite NOAA GOES-19 ABI (`s3://noaa-goes19`) para R2 v2.

Extrai observações de alta frequência (`10 min`) sobre os picos públicos e pontos de calibração
com isolamento estrito de privacidade (`v2/observacoes/goes19_abi/` vs
`v2/calibracao/observacoes/goes19_abi/`):
- `ABI-L2-CMIPF` (`C13`, `10,3 µm`, `2 km`): temperatura de brilho no ponto e vizinhanças `15/25 km`,
  fração de nuvens frias (`< -40 °C` e `< -60 °C`) e taxa de resfriamento em `10 min` (precursor
  físico de convecção e raios para nowcasting);
- `ABI-L2-ACHAF` (`10 km`, `1,6 MB`): altura de topo de nuvem no ponto e máxima em `25 km`;
- `ABI-L2-DSRF` (`2 km`, período diurno `09:00–22:59 UTC`): radiação solar de ondas curtas para
  calibração de secagem de rocha e auditoria independente de piranômetros INMET.
"""

from __future__ import annotations

import asyncio
import io
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import h5py
import httpx
import numpy as np
import polars as pl

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.configuracao import URL_GOES19_S3, URL_INDICE_PICOS
from aresta_pipelines.producao.pontos_producao import (
    PontoProducao,
    carregar_picos_publicos_http,
    carregar_pontos_calibracao_supabase,
)
from aresta_pipelines.producao.r2_sigv4 import (
    CHAVE_ESTADO_COLETA_ABI,
    InterfaceClienteR2,
    ler_json_r2,
    relatar_erro_sentry,
    salvar_json_r2,
)

SERVICO_SENTRY_ABI = "aresta-pipelines-goes19-abi-30m"
PRODUTO_ABI_C13 = "ABI-L2-CMIPF"
PRODUTO_ABI_ACHAF = "ABI-L2-ACHAF"
PRODUTO_ABI_DSRF = "ABI-L2-DSRF"
HORA_INICIO_DSRF_UTC = 9
HORA_FIM_DSRF_UTC = 23

_NS_S3 = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_RE_TS_GOES = re.compile(
    r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)"
    r"_e(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)"
    r"_c(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)"
)


@dataclass(frozen=True)
class ConfiguracaoColetaAbi:
    """Parâmetros operacionais do ciclo incremental de coleta GOES-19 ABI."""

    cliente_r2: InterfaceClienteR2
    url_indice_picos: str = URL_INDICE_PICOS
    supabase_url: str | None = None
    supabase_secret_key: str | None = None
    url_goes19_s3: str = URL_GOES19_S3
    dsn_sentry: str | None = None
    incluir_achaf: bool = True
    incluir_dsrf: bool = True
    horas_lookback: int = 2
    margem_publicacao_min: int = 8
    atraso_retry_s: float = 0.4
    agora: datetime | None = None


def _escalar_float(val: object) -> float:
    return float(np.asarray(val).flat[0])


def extrair_tempos_chave_goes(chave: str) -> tuple[datetime, datetime, datetime]:
    """Extrai `(scan_inicio_utc, scan_fim_utc, criado_em_utc)` de uma chave NOAA GOES-R."""
    m = _RE_TS_GOES.search(chave)
    if not m:
        raise ValueError(f"Timestamp GOES inválido na chave: {chave}")
    g = [int(x) for x in m.groups()]

    def _montar(ano: int, doy: int, hh: int, mm: int, ss: int, ds: int) -> datetime:
        return datetime(ano, 1, 1, tzinfo=UTC) + timedelta(
            days=doy - 1, hours=hh, minutes=mm, seconds=ss, microseconds=ds * 100_000
        )

    return _montar(*g[0:6]), _montar(*g[6:12]), _montar(*g[12:18])


def latlon_para_abi_yx(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    proj_attrs: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Converte `(lat, lon)` geodéticos em `(y, x)` radianos na grade fixa GOES-R (PUG 5.1.2.8.2)."""
    r_eq = _escalar_float(proj_attrs["semi_major_axis"])
    r_pol = _escalar_float(proj_attrs["semi_minor_axis"])
    altura_h = _escalar_float(proj_attrs["perspective_point_height"]) + r_eq
    lon_0 = np.deg2rad(_escalar_float(proj_attrs["longitude_of_projection_origin"]))
    e2 = (r_eq**2 - r_pol**2) / (r_eq**2)

    phi = np.deg2rad(lat_deg)
    lam = np.deg2rad(lon_deg)
    phi_c = np.arctan((r_pol**2 / r_eq**2) * np.tan(phi))
    r_c = r_pol / np.sqrt(1.0 - e2 * (np.cos(phi_c) ** 2))

    s_x = altura_h - r_c * np.cos(phi_c) * np.cos(lam - lon_0)
    s_y = -r_c * np.cos(phi_c) * np.sin(lam - lon_0)
    s_z = r_c * np.sin(phi_c)
    visivel = altura_h * (altura_h - s_x) >= (s_y**2 + (r_eq**2 / r_pol**2) * s_z**2)

    sweep = proj_attrs.get("sweep_angle_axis", "x")
    sweep_str = sweep.decode() if isinstance(sweep, bytes) else str(sweep)
    norma = np.sqrt(s_x**2 + s_y**2 + s_z**2)
    if sweep_str == "x":
        y_rad = np.arctan(s_z / s_x)
        x_rad = np.arcsin(-s_y / norma)
    else:
        y_rad = np.arcsin(s_z / norma)
        x_rad = np.arctan(-s_y / s_x)
    return np.where(visivel, y_rad, np.nan), np.where(visivel, x_rad, np.nan)


def abi_yx_para_latlon(
    y_rad: np.ndarray,
    x_rad: np.ndarray,
    proj_attrs: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Converte `(y, x)` radianos da grade fixa GOES-R para `(lat, lon)` geodéticos (PUG 5.1.2.8.1)."""
    r_eq = _escalar_float(proj_attrs["semi_major_axis"])
    r_pol = _escalar_float(proj_attrs["semi_minor_axis"])
    altura_h = _escalar_float(proj_attrs["perspective_point_height"]) + r_eq
    lon_0 = np.deg2rad(_escalar_float(proj_attrs["longitude_of_projection_origin"]))

    sin_x, cos_x = np.sin(x_rad), np.cos(x_rad)
    sin_y, cos_y = np.sin(y_rad), np.cos(y_rad)
    a = sin_x**2 + (cos_x**2) * (cos_y**2 + (r_eq**2 / r_pol**2) * (sin_y**2))
    b = -2.0 * altura_h * cos_x * cos_y
    c = altura_h**2 - r_eq**2
    disc = b**2 - 4.0 * a * c
    r_s = np.where(disc >= 0.0, (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a), np.nan)

    s_x = r_s * cos_x * cos_y
    s_y = -r_s * sin_x
    s_z = r_s * cos_x * sin_y
    lat = np.rad2deg(np.arctan((r_eq**2 / r_pol**2) * (s_z / np.sqrt((altura_h - s_x) ** 2 + s_y**2))))
    lon = np.rad2deg(lon_0 - np.arctan2(s_y, altura_h - s_x))
    return lat, lon


def deduplicar_pontos_abi(
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
) -> tuple[list[PontoProducao], list[PontoProducao]]:
    """Deduplica coordenadas arredondadas a 4 casas priorizando o escopo `publico`."""
    vistos_pub: dict[tuple[float, float], PontoProducao] = {}
    for p in pontos_publicos:
        chave = (round(p.latitude, 4), round(p.longitude, 4))
        vistos_pub[chave] = PontoProducao("publico", chave[0], chave[1])

    vistos_cal: dict[tuple[float, float], PontoProducao] = {}
    for p in pontos_calibracao:
        chave = (round(p.latitude, 4), round(p.longitude, 4))
        if chave in vistos_pub:
            continue
        vistos_cal[chave] = PontoProducao("calibracao", chave[0], chave[1])

    return (
        sorted(vistos_pub.values(), key=lambda p: (p.latitude, p.longitude)),
        sorted(vistos_cal.values(), key=lambda p: (p.latitude, p.longitude)),
    )


def _ler_fatia_abi_para_pontos(
    conteudo_nc: bytes,
    variavel: str,
    pontos: list[PontoProducao],
    raio_max_km: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lê apenas a fatia mínima HDF5 necessária em torno de `pontos` e desempacota `variavel`."""
    lats = np.array([p.latitude for p in pontos], dtype=np.float64)
    lons = np.array([p.longitude for p in pontos], dtype=np.float64)

    with h5py.File(io.BytesIO(conteudo_nc), "r") as f:
        proj = {k: f["goes_imager_projection"].attrs[k] for k in f["goes_imager_projection"].attrs}
        y_ds, x_ds = f["y"], f["x"]
        y_rad = y_ds[:].astype(np.float64) * _escalar_float(y_ds.attrs["scale_factor"]) + _escalar_float(
            y_ds.attrs["add_offset"]
        )
        x_rad = x_ds[:].astype(np.float64) * _escalar_float(x_ds.attrs["scale_factor"]) + _escalar_float(
            x_ds.attrs["add_offset"]
        )
        ny, nx = len(y_rad), len(x_rad)
        dy, dx = float(y_rad[1] - y_rad[0]), float(x_rad[1] - x_rad[0])

        py, px = latlon_para_abi_yx(lats, lons, proj)
        iy_f = np.round((py - y_rad[0]) / dy)
        ix_f = np.round((px - x_rad[0]) / dx)
        validos = np.isfinite(py) & (iy_f >= 0) & (iy_f < ny) & (ix_f >= 0) & (ix_f < nx)
        if not np.any(validos):
            vazio = np.empty((0, 0), dtype=np.float32)
            zeros_i = np.zeros(len(pontos), dtype=np.int32)
            ones_f = np.ones(len(pontos), dtype=np.float64)
            return vazio, validos, zeros_i, zeros_i, ones_f, ones_f

        la0, lo0 = abi_yx_para_latlon(py, px, proj)
        la_y, lo_y = abi_yx_para_latlon(py + abs(dy), px, proj)
        la_x, lo_x = abi_yx_para_latlon(py, px + abs(dx), proj)
        cos_lat = np.cos(np.deg2rad(lats))
        km_py = np.hypot((la_y - la0) * 111.1, (lo_y - lo0) * 111.1 * cos_lat)
        km_px = np.hypot((la_x - la0) * 111.1, (lo_x - lo0) * 111.1 * cos_lat)

        iy_v = iy_f[validos].astype(np.int32)
        ix_v = ix_f[validos].astype(np.int32)
        margem_y = int(np.ceil(raio_max_km / float(np.nanmin(km_py[validos])))) + 1
        margem_x = int(np.ceil(raio_max_km / float(np.nanmin(km_px[validos])))) + 1
        y0 = max(0, int(iy_v.min()) - margem_y)
        y1 = min(ny, int(iy_v.max()) + margem_y + 1)
        x0 = max(0, int(ix_v.min()) - margem_x)
        x1 = min(nx, int(ix_v.max()) + margem_x + 1)

        ds = f[variavel]
        bruto = ds[y0:y1, x0:x1]
        unsigned = str(ds.attrs.get("_Unsigned", "")).lower() in ("true", "b'true'")
        arr_i = bruto.view(np.uint16) if (unsigned and bruto.dtype == np.int16) else bruto
        sf = _escalar_float(ds.attrs["scale_factor"]) if "scale_factor" in ds.attrs else 1.0
        ao = _escalar_float(ds.attrs["add_offset"]) if "add_offset" in ds.attrs else 0.0
        vals = arr_i.astype(np.float32) * np.float32(sf) + np.float32(ao)

        if "_FillValue" in ds.attrs:
            fv = ds.attrs["_FillValue"]
            fv_i = (
                int(np.asarray(fv).view(np.uint16).flat[0])
                if (unsigned and bruto.dtype == np.int16)
                else int(np.asarray(fv).flat[0])
            )
            vals = np.where(arr_i == fv_i, np.nan, vals)
        if "DQF" in f:
            dqf = f["DQF"][y0:y1, x0:x1]
            vals = np.where(dqf == 0, vals, np.nan)

    ry = np.where(validos, iy_f - y0, 0).astype(np.int32)
    rx = np.where(validos, ix_f - x0, 0).astype(np.int32)
    return vals, validos, ry, rx, km_py, km_px


def extrair_metricas_c13_netcdf(
    conteudo_nc: bytes,
    pontos: list[PontoProducao],
) -> dict[str, np.ndarray]:
    """Extrai métricas de temperatura de brilho `C13` (`2 km`) no ponto e vizinhanças `15/25 km`."""
    n = len(pontos)
    vals, validos, ry, rx, km_py, km_px = _ler_fatia_abi_para_pontos(conteudo_nc, "CMI", pontos, 25.0)
    ponto_k = np.full(n, np.nan, dtype=np.float32)
    min15 = np.full(n, np.nan, dtype=np.float32)
    min25 = np.full(n, np.nan, dtype=np.float32)
    p10_25 = np.full(n, np.nan, dtype=np.float32)
    f_m40 = np.full(n, np.nan, dtype=np.float32)
    f_m60 = np.full(n, np.nan, dtype=np.float32)

    ny_s, nx_s = vals.shape
    for i in np.nonzero(validos)[0]:
        ponto_k[i] = vals[ry[i], rx[i]]
        hy = int(np.ceil(25.0 / km_py[i]))
        hx = int(np.ceil(25.0 / km_px[i]))
        ya, yb = max(0, ry[i] - hy), min(ny_s, ry[i] + hy + 1)
        xa, xb = max(0, rx[i] - hx), min(nx_s, rx[i] + hx + 1)
        yy, xx = np.meshgrid(np.arange(ya, yb) - ry[i], np.arange(xa, xb) - rx[i], indexing="ij")
        d2 = (yy * km_py[i]) ** 2 + (xx * km_px[i]) ** 2
        bloco = vals[ya:yb, xa:xb]

        v15 = bloco[d2 <= 15.0**2]
        v15_ok = v15[np.isfinite(v15)]
        if len(v15_ok):
            min15[i] = np.float32(np.min(v15_ok))

        v25 = bloco[d2 <= 25.0**2]
        v25_ok = v25[np.isfinite(v25)]
        if len(v25_ok):
            min25[i] = np.float32(np.min(v25_ok))
            p10_25[i] = np.float32(np.percentile(v25_ok, 10))
            f_m40[i] = np.float32(np.mean(v25_ok < 233.15))
            f_m60[i] = np.float32(np.mean(v25_ok < 213.15))

    return {
        "tb_c13_ponto_k": ponto_k,
        "tb_c13_min_15km_k": min15,
        "tb_c13_min_25km_k": min25,
        "tb_c13_p10_25km_k": p10_25,
        "frac_nuvem_fria_m40c_25km": f_m40,
        "frac_nuvem_fria_m60c_25km": f_m60,
    }


def extrair_metricas_produto_auxiliar_netcdf(
    conteudo_nc: bytes,
    variavel: str,
    pontos: list[PontoProducao],
    raio_km: float,
    agregacao: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrai `(valor_ponto, valor_vizinhanca)` de um produto auxiliar ABI (`ACHAF` ou `DSRF`)."""
    n = len(pontos)
    vals, validos, ry, rx, km_py, km_px = _ler_fatia_abi_para_pontos(
        conteudo_nc, variavel, pontos, raio_km
    )
    v_ponto = np.full(n, np.nan, dtype=np.float32)
    v_viz = np.full(n, np.nan, dtype=np.float32)
    ny_s, nx_s = vals.shape

    for i in np.nonzero(validos)[0]:
        v_ponto[i] = vals[ry[i], rx[i]]
        hy = int(np.ceil(raio_km / km_py[i]))
        hx = int(np.ceil(raio_km / km_px[i]))
        ya, yb = max(0, ry[i] - hy), min(ny_s, ry[i] + hy + 1)
        xa, xb = max(0, rx[i] - hx), min(nx_s, rx[i] + hx + 1)
        yy, xx = np.meshgrid(np.arange(ya, yb) - ry[i], np.arange(xa, xb) - rx[i], indexing="ij")
        d2 = (yy * km_py[i]) ** 2 + (xx * km_px[i]) ** 2
        amostra = vals[ya:yb, xa:xb][d2 <= raio_km**2]
        amostra_ok = amostra[np.isfinite(amostra)]
        if len(amostra_ok):
            v_viz[i] = np.float32(np.max(amostra_ok) if agregacao == "max" else np.mean(amostra_ok))
    return v_ponto, v_viz


async def listar_chaves_abi_hora(
    cliente: httpx.AsyncClient,
    produto: str,
    dia: date,
    hora_utc: int,
    filtro_banda: str | None = None,
    url_base_s3: str = URL_GOES19_S3,
    atraso_retry_s: float = 0.4,
) -> list[str]:
    """Lista todas as chaves `.nc` publicadas em `(produto, dia, hora_utc)` no bucket `noaa-goes19`."""
    doy = dia.timetuple().tm_yday
    prefixo = f"{produto}/{dia.year:04d}/{doy:03d}/{hora_utc:02d}/"
    url = f"{url_base_s3.rstrip('/')}/?list-type=2&prefix={prefixo}&max-keys=1000"
    resp = await requisitar_com_retry(cliente, "GET", url, atraso_retry_s=atraso_retry_s)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return sorted(
        el.text
        for el in root.findall("s3:Contents/s3:Key", _NS_S3)
        if el.text and el.text.endswith(".nc") and (filtro_banda is None or filtro_banda in el.text)
    )


def _df_parquet_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd", compression_level=6)
    return buf.getvalue()


async def executar_ciclo_goes19_abi(cfg: ConfiguracaoColetaAbi) -> dict[str, object]:
    """Executa um tick incremental (30 min) do GOES-19 ABI (`C13` + `ACHAF` + `DSRF` diurno)."""
    agora = cfg.agora or datetime.now(tz=UTC)
    erros: list[dict[str, str]] = []
    pontos_pub_raw = carregar_picos_publicos_http(cfg.url_indice_picos)
    pontos_cal_raw = carregar_pontos_calibracao_supabase(cfg.supabase_url, cfg.supabase_secret_key)
    pontos_pub, pontos_cal = deduplicar_pontos_abi(pontos_pub_raw, pontos_cal_raw)
    todos_pontos = [*pontos_pub, *pontos_cal]
    if not todos_pontos:
        return {"executado_em": agora.isoformat(), "status": "sem_pontos", "erros": erros}

    estado = ler_json_r2(cfg.cliente_r2, CHAVE_ESTADO_COLETA_ABI) or {
        "versao_schema": 1,
        "ultima_chave_c13": "",
    }
    ultima_chave = str(estado.get("ultima_chave_c13", ""))
    horas_alvo = sorted(
        {(agora - timedelta(hours=h)).replace(minute=0, second=0, microsecond=0) for h in range(cfg.horas_lookback + 1)}
    )
    teto_fim = agora - timedelta(minutes=cfg.margem_publicacao_min)
    base_s3 = cfg.url_goes19_s3.rstrip("/")

    async with httpx.AsyncClient(timeout=45.0) as cli:
        listas_c13 = await asyncio.gather(
            *(
                listar_chaves_abi_hora(
                    cli, PRODUTO_ABI_C13, dt.date(), dt.hour, "C13_", base_s3, cfg.atraso_retry_s
                )
                for dt in horas_alvo
            )
        )
        candidatos = sorted(k for sub in listas_c13 for k in sub if k > ultima_chave)
        novos_meta: list[tuple[str, datetime, datetime]] = []
        for k in candidatos:
            ini_dt, fim_dt, _ = extrair_tempos_chave_goes(k)
            if fim_dt <= teto_fim:
                novos_meta.append((k, ini_dt, fim_dt))

        if not novos_meta:
            return {"executado_em": agora.isoformat(), "status": "sem_scans_novos", "erros": erros}

        # Referência anterior (-10 min) para taxa de resfriamento do 1º scan novo sem vazar coordenadas no JSON
        min15_prev: np.ndarray | None = None
        ini_prev: datetime | None = None
        if ultima_chave:
            ini_u, _, _ = extrair_tempos_chave_goes(ultima_chave)
            if timedelta(minutes=5) <= (novos_meta[0][1] - ini_u) <= timedelta(minutes=15):
                r_prev = await requisitar_com_retry(
                    cli, "GET", f"{base_s3}/{ultima_chave}", atraso_retry_s=cfg.atraso_retry_s
                )
                r_prev.raise_for_status()
                min15_prev = extrair_metricas_c13_netcdf(r_prev.content, todos_pontos)["tb_c13_min_15km_k"]
                ini_prev = ini_u

        semaforo_dl = asyncio.Semaphore(6)

        async def _baixar_bytes(chave: str) -> bytes:
            async with semaforo_dl:
                r = await requisitar_com_retry(
                    cli, "GET", f"{base_s3}/{chave}", atraso_retry_s=cfg.atraso_retry_s
                )
                r.raise_for_status()
                return r.content

        c13_blobs = await asyncio.gather(*(_baixar_bytes(k) for k, _, _ in novos_meta))

        # Produtos auxiliares pareados por timestamp exato de início do scan
        achaf_por_ini: dict[datetime, tuple[np.ndarray, np.ndarray]] = {}
        dsrf_por_ini: dict[datetime, tuple[np.ndarray, np.ndarray]] = {}
        horas_novos = sorted({ini.replace(minute=0, second=0, microsecond=0) for _, ini, _ in novos_meta})
        inis_novos = {ini for _, ini, _ in novos_meta}

        async def _coletar_auxiliar(
            produto: str,
            variavel: str,
            raio_km: float,
            agregacao: str,
            horas_filtradas: list[datetime],
            destino: dict[datetime, tuple[np.ndarray, np.ndarray]],
        ) -> None:
            try:
                listas = await asyncio.gather(
                    *(
                        listar_chaves_abi_hora(
                            cli, produto, dt.date(), dt.hour, None, base_s3, cfg.atraso_retry_s
                        )
                        for dt in horas_filtradas
                    )
                )
                pareados = [
                    (k, extrair_tempos_chave_goes(k)[0])
                    for sub in listas
                    for k in sub
                    if extrair_tempos_chave_goes(k)[0] in inis_novos
                ]
                blobs = await asyncio.gather(*(_baixar_bytes(k) for k, _ in pareados))
                for (_, ini_aux), blob in zip(pareados, blobs, strict=True):
                    destino[ini_aux] = extrair_metricas_produto_auxiliar_netcdf(
                        blob, variavel, todos_pontos, raio_km, agregacao
                    )
            except Exception as exc:
                erros.append({"contexto": f"goes19_abi:{produto}", "erro": f"{type(exc).__name__}: {exc}"})
                relatar_erro_sentry(cfg.dsn_sentry, SERVICO_SENTRY_ABI, f"goes19_abi:{produto}", exc)

        if cfg.incluir_achaf:
            await _coletar_auxiliar(PRODUTO_ABI_ACHAF, "HT", 25.0, "max", horas_novos, achaf_por_ini)
        if cfg.incluir_dsrf:
            horas_diurnas = [h for h in horas_novos if HORA_INICIO_DSRF_UTC <= h.hour < HORA_FIM_DSRF_UTC]
            if horas_diurnas:
                await _coletar_auxiliar(PRODUTO_ABI_DSRF, "DSR", 15.0, "mean", horas_diurnas, dsrf_por_ini)

    # Consolida todos os scans novos em tabela única antes de particionar por escopo e dia UTC
    n_pts = len(todos_pontos)
    nan_pts = np.full(n_pts, np.nan, dtype=np.float32)
    blocos_df: list[pl.DataFrame] = []
    for (_, ini_dt, fim_dt), blob_c13 in zip(novos_meta, c13_blobs, strict=True):
        met = extrair_metricas_c13_netcdf(blob_c13, todos_pontos)
        if min15_prev is not None and ini_prev is not None and timedelta(minutes=5) <= (ini_dt - ini_prev) <= timedelta(minutes=15):
            taxa_10m = (met["tb_c13_min_15km_k"] - min15_prev).astype(np.float32)
        else:
            taxa_10m = nan_pts.copy()
        min15_prev = met["tb_c13_min_15km_k"]
        ini_prev = ini_dt

        ht_p, ht_max = achaf_por_ini.get(ini_dt, (nan_pts, nan_pts))
        dsr_p, dsr_med = dsrf_por_ini.get(ini_dt, (nan_pts, nan_pts))
        blocos_df.append(
            pl.DataFrame(
                {
                    "scan_inicio_utc": pl.Series([ini_dt] * n_pts).cast(pl.Datetime("us", "UTC")),
                    "scan_fim_utc": pl.Series([fim_dt] * n_pts).cast(pl.Datetime("us", "UTC")),
                    "escopo": [p.escopo for p in todos_pontos],
                    "latitude": pl.Series([p.latitude for p in todos_pontos], dtype=pl.Float32),
                    "longitude": pl.Series([p.longitude for p in todos_pontos], dtype=pl.Float32),
                    "tb_c13_ponto_k": pl.Series(met["tb_c13_ponto_k"], dtype=pl.Float32),
                    "tb_c13_min_15km_k": pl.Series(met["tb_c13_min_15km_k"], dtype=pl.Float32),
                    "tb_c13_min_25km_k": pl.Series(met["tb_c13_min_25km_k"], dtype=pl.Float32),
                    "tb_c13_p10_25km_k": pl.Series(met["tb_c13_p10_25km_k"], dtype=pl.Float32),
                    "frac_nuvem_fria_m40c_25km": pl.Series(met["frac_nuvem_fria_m40c_25km"], dtype=pl.Float32),
                    "frac_nuvem_fria_m60c_25km": pl.Series(met["frac_nuvem_fria_m60c_25km"], dtype=pl.Float32),
                    "taxa_resfriamento_10m_k": pl.Series(taxa_10m, dtype=pl.Float32),
                    "altura_topo_nuvem_m": pl.Series(ht_p, dtype=pl.Float32),
                    "altura_topo_nuvem_max_25km_m": pl.Series(ht_max, dtype=pl.Float32),
                    "radiacao_solar_wm2": pl.Series(dsr_p, dtype=pl.Float32),
                    "radiacao_solar_media_15km_wm2": pl.Series(dsr_med, dtype=pl.Float32),
                }
            )
        )

    df_total = pl.concat(blocos_df)
    carimbo = agora.strftime("%Y%m%dT%H%M%SZ")
    chaves_pub: list[str] = []
    for (escopo_val, dia_val), sub_df in (
        df_total.with_columns(pl.col("scan_inicio_utc").dt.date().alias("_d"))
        .group_by(["escopo", "_d"])
    ):
        d_utc: date = dia_val  # type: ignore[assignment]
        prefixo = (
            "v2/observacoes/goes19_abi"
            if escopo_val == "publico"
            else "v2/calibracao/observacoes/goes19_abi"
        )
        part = f"ano={d_utc.year:04d}/mes={d_utc.month:02d}/dia={d_utc.day:02d}"
        chave_r2 = f"{prefixo}/{part}/abi_{carimbo}.parquet"
        cfg.cliente_r2.publicar_objeto(
            chave_r2,
            _df_parquet_bytes(sub_df.drop(["_d", "escopo"]).sort(["scan_inicio_utc", "latitude", "longitude"])),
            "application/vnd.apache.parquet",
        )
        chaves_pub.append(chave_r2)

    estado["ultima_chave_c13"] = novos_meta[-1][0]
    estado["atualizado_em"] = agora.isoformat()
    salvar_json_r2(cfg.cliente_r2, CHAVE_ESTADO_COLETA_ABI, estado)
    return {
        "executado_em": agora.isoformat(),
        "status": "ok",
        "scans_novos": len(novos_meta),
        "chaves_publicadas": sorted(chaves_pub),
        "erros": erros,
    }
