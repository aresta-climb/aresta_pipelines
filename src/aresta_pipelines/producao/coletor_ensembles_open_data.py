# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletores diretos de ensembles nos buckets públicos AWS Open Data e ECMWF Open Data (`$0,00`).

Substitui integralmente o consumo de `ensemble-api.open-meteo.com` para 4 fontes pesadas,
eliminando o gargalo horário (`5.000` chamadas/hora) sem depender de `static/meta.json`:
- `ncep_aigefs025`: NOAA AIGEFS (31 membros, 6 h, GRIB2 + `.idx` via HTTP Range em `s3://noaa-nws-graphcastgfs-pds`);
- `ncep_gefs025_cape`: NOAA GEFS `CAPE:surface` (31 membros, 3 h, GRIB2 + `.idx` via HTTP Range em `s3://noaa-gefs-pds`);
- `ecmwf_ifs025_ensemble_cape`: ECMWF IFS-ENS `mucape` (51 membros: `oper` + 50 `enfo`, GRIB2 + `.index` via HTTP Range no GCS `ecmwf-open-data`);
- `ukmo_global_ensemble_20km`: Met Office MOGREPS-G (18 membros, NetCDF4/HDF5 em `s3://met-office-global-ensemble-model-data`).
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import gribberish
import h5py
import httpx
import numpy as np

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.coletores.open_meteo_s3 import sanitizar_variavel_open_meteo
from aresta_pipelines.configuracao import HORIZONTE_ANALISE_HORAS
from aresta_pipelines.producao.pontos_producao import (
    CelulaProducao,
    PontoProducao,
    deduplicar_celulas_grade_regular,
)
from aresta_pipelines.producao.r2_sigv4 import InterfaceClienteR2
from aresta_pipelines.producao.resumo_ensemble import publicar_parquets_ensemble_r2

URL_AIGEFS_S3_PADRAO = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"
URL_GEFS_S3_PADRAO = "https://noaa-gefs-pds.s3.amazonaws.com"
URL_ECMWF_GCS_PADRAO = "https://storage.googleapis.com/ecmwf-open-data"
URL_UKMO_MOGREPS_S3_PADRAO = "https://met-office-global-ensemble-model-data.s3.eu-west-2.amazonaws.com"

FONTES_ENSEMBLES_OPEN_DATA: tuple[str, ...] = (
    "ncep_aigefs025",
    "ncep_gefs025_cape",
    "ecmwf_ifs025_ensemble_cape",
    "ecmwf_ifs025_ensemble_12z",
    "ukmo_global_ensemble_20km",
)

PARAMS_ECMWF_ENS_12Z: frozenset[str] = frozenset({"tp", "2t", "2d", "10u", "10v", "ssrd"})

MEMBROS_AIGEFS_PADRAO: tuple[str, ...] = tuple(f"mem{i:03d}" for i in range(31))
PASSOS_AIGEFS_PADRAO: tuple[int, ...] = tuple(range(6, HORIZONTE_ANALISE_HORAS + 1, 6))

MEMBROS_GEFS_PADRAO: tuple[str, ...] = ("gec00", *(f"gep{i:02d}" for i in range(1, 31)))
PASSOS_GEFS_PADRAO: tuple[int, ...] = tuple(range(0, HORIZONTE_ANALISE_HORAS + 1, 3))

PASSOS_ECMWF_PADRAO: tuple[int, ...] = (
    *range(0, 145, 3),
    *range(150, HORIZONTE_ANALISE_HORAS + 1, 6),
)

PASSOS_UKMO_PRECIP_1H_PADRAO: tuple[int, ...] = tuple(range(1, 133))
PASSOS_UKMO_PRECIP_3H_PADRAO: tuple[int, ...] = tuple(range(135, HORIZONTE_ANALISE_HORAS + 1, 3))
PASSOS_UKMO_ESTADO_PADRAO: tuple[int, ...] = tuple(range(0, HORIZONTE_ANALISE_HORAS + 1, 3))


def gerar_ciclos_candidatos_utc(agora: datetime, horas_janela: int = 24) -> list[datetime]:
    """Retorna ciclos sinóticos `00/06/12/18Z` em UTC dos últimos `horas_janela` (mais recente primeiro)."""
    hora_base = (agora.hour // 6) * 6
    ultimo = agora.replace(hour=hora_base, minute=0, second=0, microsecond=0)
    n_ciclos = (horas_janela // 6) + 1
    return [ultimo - timedelta(hours=6 * k) for k in range(n_ciclos)]


def parsear_idx_noaa(texto_idx: str) -> list[tuple[str, int, int | None]]:
    """Converte um `.idx` NOAA em lista de `(linha, inicio_byte, fim_byte_inclusivo_ou_none)`."""
    linhas = [ln.strip() for ln in texto_idx.splitlines() if ln.strip()]
    offsets = [int(ln.split(":")[1]) for ln in linhas]
    resultado: list[tuple[str, int, int | None]] = []
    for i, ln in enumerate(linhas):
        fim = offsets[i + 1] - 1 if i + 1 < len(offsets) else None
        resultado.append((ln, offsets[i], fim))
    return resultado


def coalescer_faixas_bytes(
    faixas: list[tuple[int, int | None]],
) -> list[tuple[int, int | None]]:
    """Agrupa faixas de bytes contíguas/sobrepostas para minimizar requisições HTTP Range."""
    if not faixas:
        return []
    ordenadas = sorted(faixas, key=lambda x: x[0])
    agrupadas: list[tuple[int, int | None]] = [ordenadas[0]]
    for ini, fim in ordenadas[1:]:
        p_ini, p_fim = agrupadas[-1]
        if p_fim is None:
            continue
        if ini <= p_fim + 1:
            novo_fim = None if fim is None else max(p_fim, fim)
            agrupadas[-1] = (p_ini, novo_fim)
        else:
            agrupadas.append((ini, fim))
    return agrupadas


def _mapear_celulas_na_grade(
    celulas: list[CelulaProducao],
    lats_grade: np.ndarray,
    lons_grade: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mapeia cada célula ao índice `(iy, ix)` mais próximo normalizando longitudes `> 180`."""
    lats = np.asarray(lats_grade, dtype=np.float64)
    lons_raw = np.asarray(lons_grade, dtype=np.float64)
    lons = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)
    ys = np.array([int(np.argmin(np.abs(lats - c.latitude))) for c in celulas], dtype=np.int64)
    xs = np.array([int(np.argmin(np.abs(lons - c.longitude))) for c in celulas], dtype=np.int64)
    return ys, xs


def _decodificar_grib2_pontos(
    buffer: bytes,
    offset_rel: int,
    celulas: list[CelulaProducao],
) -> np.ndarray:
    """Decodifica uma mensagem GRIB2 via `gribberish` e extrai os valores nas células solicitadas."""
    meta = gribberish.parse_grib_message_metadata(buffer, offset_rel)
    lats, lons = meta.latlng()
    ys, xs = _mapear_celulas_na_grade(celulas, np.asarray(lats), np.asarray(lons))
    arr = gribberish.parse_grib_array(buffer, offset_rel).reshape(meta.grid_shape)
    return np.asarray(arr[ys, xs], dtype=np.float32)


def _decodificar_netcdf_mogreps_pontos(
    conteudo_nc: bytes,
    nome_dataset: str,
    celulas: list[CelulaProducao],
) -> np.ndarray:
    """Lê um NetCDF4/HDF5 do MOGREPS-G em memória via `h5py` extraindo `(M, C)` float32."""
    with h5py.File(io.BytesIO(conteudo_nc), "r") as arq:
        lats = np.asarray(arq["latitude"][:], dtype=np.float64)
        lons = np.asarray(arq["longitude"][:], dtype=np.float64)
        ys, xs = _mapear_celulas_na_grade(celulas, lats, lons)
        ds = arq[nome_dataset]
        n_m = int(ds.shape[0])
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        sub = np.asarray(ds[:, y_min : y_max + 1, x_min : x_max + 1], dtype=np.float32)
        return np.asarray(sub[:, ys - y_min, xs - x_min], dtype=np.float32).reshape(n_m, len(celulas))


class _RodadaEmPublicacao(Exception):
    """Sinaliza corrida transitória de publicação (`.index` presente, `.grib2` ainda retornando 404)."""


def _passo_sentinela_ecmwf(ciclo: datetime, passo_sentinela: int) -> int:
    """Limita o passo sentinela a `144 h` nos ciclos `06Z`/`18Z` do ECMWF (teto nativo da fonte)."""
    return min(passo_sentinela, 144) if ciclo.hour in (6, 18) else passo_sentinela


async def _descobrir_rodada_por_head(
    cli: httpx.AsyncClient,
    agora: datetime,
    montar_url_sentinela: Callable[[datetime], str | tuple[str, ...]],
    atraso_retry_s: float,
    ciclos: list[datetime] | None = None,
) -> datetime | None:
    """Percorre ciclos candidatos em ordem reversa até todas as URLs sentinela responderem `HEAD 200`."""
    for ciclo in ciclos if ciclos is not None else gerar_ciclos_candidatos_utc(agora):
        urls = montar_url_sentinela(ciclo)
        lista_urls = (urls,) if isinstance(urls, str) else urls
        todos_ok = True
        for url in lista_urls:
            resp = await requisitar_com_retry(
                cli, "HEAD", url, atraso_retry_s=atraso_retry_s
            )
            if resp.status_code != 200:
                todos_ok = False
                break
        if todos_ok:
            return ciclo
    return None


async def _requisitar_range_bytes(
    cli: httpx.AsyncClient,
    url: str,
    inicio: int,
    fim: int | None,
    atraso_retry_s: float,
    tolerar_404_publicacao: bool = False,
) -> bytes:
    cab = {"Range": f"bytes={inicio}-{fim}"} if fim is not None else {"Range": f"bytes={inicio}-"}
    resp = await requisitar_com_retry(cli, "GET", url, headers=cab, atraso_retry_s=atraso_retry_s)
    if tolerar_404_publicacao and resp.status_code == 404:
        raise _RodadaEmPublicacao(f"Objeto GRIB2 ainda em publicação (404): {url}")
    resp.raise_for_status()
    return resp.content


async def coletar_aigefs_open_data(
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    url_base: str = URL_AIGEFS_S3_PADRAO,
    membros: tuple[str, ...] = MEMBROS_AIGEFS_PADRAO,
    passos_horas: tuple[int, ...] = PASSOS_AIGEFS_PADRAO,
    passo_sentinela: int = HORIZONTE_ANALISE_HORAS,
    agora: datetime | None = None,
    atraso_retry_s: float = 0.4,
    concorrencia: int = 32,
) -> dict[str, object]:
    """Coleta NOAA AIGEFS (31 membros, 6 h) direto do AWS Open Data via HTTP Range + `gribberish`."""
    ref_agora = agora or datetime.now(tz=UTC)
    base = url_base.rstrip("/")
    cels_pub, cels_cal = deduplicar_celulas_grade_regular(
        pontos_publicos, pontos_calibracao, 0.25, ny=721, nx=1440
    )
    todas = [*cels_pub, *cels_cal]
    if not todas:
        return {"fonte_id": "ncep_aigefs025", "status": "sem_pontos"}

    def _url_grib(ciclo: datetime, mem: str, passo: int) -> str:
        ymd = ciclo.strftime("%Y%m%d")
        hh = ciclo.strftime("%H")
        return f"{base}/EAGLE_ensemble/aigefs.{ymd}/{hh}/{mem}/model/atmos/grib2/aigefs.t{hh}z.sfc.f{passo:03d}.grib2"

    semaforo = asyncio.Semaphore(concorrencia)
    async with httpx.AsyncClient(
        timeout=45.0,
        limits=httpx.Limits(max_connections=concorrencia + 8, max_keepalive_connections=concorrencia),
    ) as cli:
        ciclo = await _descobrir_rodada_por_head(
            cli, ref_agora, lambda c: f"{_url_grib(c, membros[-1], passo_sentinela)}.idx", atraso_retry_s
        )
        if ciclo is None:
            return {"fonte_id": "ncep_aigefs025", "status": "rodada_indisponivel"}
        init_ts = int(ciclo.timestamp())
        if init_ts <= ultimo_init_ts:
            return {"fonte_id": "ncep_aigefs025", "status": "sem_rodada_nova", "init_ts": init_ts}

        n_m, n_t, n_c = len(membros), len(passos_horas), len(todas)
        chuva = np.full((n_m, n_t, n_c), np.nan, dtype=np.float32)
        temp = np.full((n_m, n_t, n_c), np.nan, dtype=np.float32)
        vento = np.full((n_m, n_t, n_c), np.nan, dtype=np.float32)

        async def _baixar_par(m_idx: int, t_idx: int) -> None:
            url_g = _url_grib(ciclo, membros[m_idx], passos_horas[t_idx])
            async with semaforo:
                r_idx = await requisitar_com_retry(cli, "GET", f"{url_g}.idx", atraso_retry_s=atraso_retry_s)
                if r_idx.status_code == 404:
                    return
                r_idx.raise_for_status()
                alvos: dict[str, tuple[int, int | None]] = {}
                for linha, ini, fim in parsear_idx_noaa(r_idx.text):
                    if ":UGRD:10 m above ground:" in linha:
                        alvos["u"] = (ini, fim)
                    elif ":VGRD:10 m above ground:" in linha:
                        alvos["v"] = (ini, fim)
                    elif ":TMP:2 m above ground:" in linha:
                        alvos["t"] = (ini, fim)
                    elif ":APCP:surface:" in linha:
                        alvos["p"] = (ini, fim)

                blocos = coalescer_faixas_bytes(list(alvos.values()))
                buffers = await asyncio.gather(
                    *(_requisitar_range_bytes(cli, url_g, b_ini, b_fim, atraso_retry_s) for b_ini, b_fim in blocos)
                )

            def _extrair(chave: str) -> np.ndarray | None:
                pos = alvos.get(chave)
                if pos is None:
                    return None
                ini_m = pos[0]
                for (b_ini, b_fim), buf in zip(blocos, buffers, strict=True):
                    if ini_m >= b_ini and (b_fim is None or ini_m <= b_fim):
                        return _decodificar_grib2_pontos(buf, ini_m - b_ini, todas)
                return None  # pragma: no cover

            def _decodificar_tudo() -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
                return _extrair("u"), _extrair("v"), _extrair("t"), _extrair("p")

            u_v, v_v, t_k, p_mm = await asyncio.to_thread(_decodificar_tudo)
            if p_mm is not None:
                chuva[m_idx, t_idx, :] = p_mm
            if t_k is not None:
                temp[m_idx, t_idx, :] = t_k - np.float32(273.15)
            if u_v is not None and v_v is not None:
                vento[m_idx, t_idx, :] = np.hypot(u_v, v_v) * np.float32(3.6)

        await asyncio.gather(
            *(_baixar_par(m_i, t_i) for m_i in range(n_m) for t_i in range(n_t))
        )

    passos_validos = [
        t_i
        for t_i in range(n_t)
        if np.any(np.isfinite(chuva[:, t_i, :]))
        or np.any(np.isfinite(temp[:, t_i, :]))
        or np.any(np.isfinite(vento[:, t_i, :]))
    ]
    valid_s = np.array([init_ts + passos_horas[t_i] * 3600 for t_i in passos_validos], dtype=np.int64)
    chaves = publicar_parquets_ensemble_r2(
        fonte_id="ncep_aigefs025",
        cels_pub=cels_pub,
        cels_cal=cels_cal,
        init_ts=init_ts,
        avail_ts=int(ref_agora.timestamp()),
        valid_s=valid_s,
        cliente_r2=cliente_r2,
        chuva_mm=chuva[:, passos_validos, :],
        temp_c=temp[:, passos_validos, :],
        vento_kmh=vento[:, passos_validos, :],
    )
    return {"fonte_id": "ncep_aigefs025", "status": "ok", "init_ts": init_ts, "chaves": chaves}


async def coletar_gefs_cape_open_data(
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    url_base: str = URL_GEFS_S3_PADRAO,
    membros: tuple[str, ...] = MEMBROS_GEFS_PADRAO,
    passos_horas: tuple[int, ...] = PASSOS_GEFS_PADRAO,
    passo_sentinela: int = HORIZONTE_ANALISE_HORAS,
    agora: datetime | None = None,
    atraso_retry_s: float = 0.4,
    concorrencia: int = 40,
) -> dict[str, object]:
    """Coleta `CAPE:surface` do NOAA GEFS (31 membros) direto de `s3://noaa-gefs-pds` via Range."""
    ref_agora = agora or datetime.now(tz=UTC)
    base = url_base.rstrip("/")
    cels_pub, cels_cal = deduplicar_celulas_grade_regular(
        pontos_publicos, pontos_calibracao, 0.25, ny=721, nx=1440
    )
    todas = [*cels_pub, *cels_cal]
    if not todas:
        return {"fonte_id": "ncep_gefs025_cape", "status": "sem_pontos"}

    def _url_grib(ciclo: datetime, mem: str, passo: int) -> str:
        ymd = ciclo.strftime("%Y%m%d")
        hh = ciclo.strftime("%H")
        return f"{base}/gefs.{ymd}/{hh}/atmos/pgrb2sp25/{mem}.t{hh}z.pgrb2s.0p25.f{passo:03d}"

    semaforo = asyncio.Semaphore(concorrencia)
    async with httpx.AsyncClient(
        timeout=45.0,
        limits=httpx.Limits(max_connections=concorrencia + 8, max_keepalive_connections=concorrencia),
    ) as cli:
        ciclo = await _descobrir_rodada_por_head(
            cli, ref_agora, lambda c: f"{_url_grib(c, membros[-1], passo_sentinela)}.idx", atraso_retry_s
        )
        if ciclo is None:
            return {"fonte_id": "ncep_gefs025_cape", "status": "rodada_indisponivel"}
        init_ts = int(ciclo.timestamp())
        if init_ts <= ultimo_init_ts:
            return {"fonte_id": "ncep_gefs025_cape", "status": "sem_rodada_nova", "init_ts": init_ts}

        n_m, n_t, n_c = len(membros), len(passos_horas), len(todas)
        cape = np.full((n_m, n_t, n_c), np.nan, dtype=np.float32)

        async def _baixar_par(m_idx: int, t_idx: int) -> None:
            url_g = _url_grib(ciclo, membros[m_idx], passos_horas[t_idx])
            async with semaforo:
                r_idx = await requisitar_com_retry(cli, "GET", f"{url_g}.idx", atraso_retry_s=atraso_retry_s)
                if r_idx.status_code == 404:
                    return
                r_idx.raise_for_status()
                alvo = next(
                    ((ini, fim) for ln, ini, fim in parsear_idx_noaa(r_idx.text) if ":CAPE:surface:" in ln),
                    None,
                )
                if alvo is None:
                    return
                dados_bin = await _requisitar_range_bytes(cli, url_g, alvo[0], alvo[1], atraso_retry_s)
            cape[m_idx, t_idx, :] = await asyncio.to_thread(_decodificar_grib2_pontos, dados_bin, 0, todas)

        await asyncio.gather(
            *(_baixar_par(m_i, t_i) for m_i in range(n_m) for t_i in range(n_t))
        )

    passos_validos = [t_i for t_i in range(n_t) if np.any(np.isfinite(cape[:, t_i, :]))]
    valid_s = np.array([init_ts + passos_horas[t_i] * 3600 for t_i in passos_validos], dtype=np.int64)
    chaves = publicar_parquets_ensemble_r2(
        fonte_id="ncep_gefs025_cape",
        cels_pub=cels_pub,
        cels_cal=cels_cal,
        init_ts=init_ts,
        avail_ts=int(ref_agora.timestamp()),
        valid_s=valid_s,
        cliente_r2=cliente_r2,
        cape_jkg=cape[:, passos_validos, :],
    )
    return {"fonte_id": "ncep_gefs025_cape", "status": "ok", "init_ts": init_ts, "chaves": chaves}


async def coletar_ecmwf_cape_open_data(
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    url_base: str = URL_ECMWF_GCS_PADRAO,
    passos_horas: tuple[int, ...] = PASSOS_ECMWF_PADRAO,
    passo_sentinela: int = HORIZONTE_ANALISE_HORAS,
    agora: datetime | None = None,
    atraso_retry_s: float = 0.4,
    concorrencia: int = 40,
) -> dict[str, object]:
    """Coleta `mucape` do ECMWF IFS-ENS (51 membros: `oper` + 50 `enfo`) no GCS `ecmwf-open-data`."""
    ref_agora = agora or datetime.now(tz=UTC)
    base = url_base.rstrip("/")
    cels_pub, cels_cal = deduplicar_celulas_grade_regular(
        pontos_publicos, pontos_calibracao, 0.25, ny=721, nx=1440
    )
    todas = [*cels_pub, *cels_cal]
    if not todas:
        return {"fonte_id": "ecmwf_ifs025_ensemble_cape", "status": "sem_pontos"}

    def _url_ecmwf(ciclo: datetime, stream: str, sufixo: str, passo: int) -> str:
        ymd = ciclo.strftime("%Y%m%d")
        hh = ciclo.strftime("%H")
        return f"{base}/{ymd}/{hh}z/ifs/0p25/{stream}/{ymd}{hh}0000-{passo}h-{stream}-{sufixo}"

    def _sentinelas_ecmwf(ciclo: datetime) -> tuple[str, str]:
        passo_efetivo = _passo_sentinela_ecmwf(ciclo, passo_sentinela)
        url_sent = _url_ecmwf(ciclo, "enfo", "ef", passo_efetivo)
        return (f"{url_sent}.index", f"{url_sent}.grib2")

    semaforo = asyncio.Semaphore(concorrencia)
    async with httpx.AsyncClient(
        timeout=45.0,
        limits=httpx.Limits(max_connections=concorrencia + 8, max_keepalive_connections=concorrencia),
    ) as cli:
        ciclo = await _descobrir_rodada_por_head(
            cli, ref_agora, _sentinelas_ecmwf, atraso_retry_s
        )
        if ciclo is None:
            return {"fonte_id": "ecmwf_ifs025_ensemble_cape", "status": "rodada_indisponivel"}
        init_ts = int(ciclo.timestamp())
        if init_ts <= ultimo_init_ts:
            return {"fonte_id": "ecmwf_ifs025_ensemble_cape", "status": "sem_rodada_nova", "init_ts": init_ts}

        async def _coletar_passo(passo: int) -> tuple[int, list[np.ndarray]]:
            url_ef = _url_ecmwf(ciclo, "enfo", "ef", passo)
            async with semaforo:
                r_ef = await requisitar_com_retry(cli, "GET", f"{url_ef}.index", atraso_retry_s=atraso_retry_s)
            if r_ef.status_code == 404:
                return passo, []
            r_ef.raise_for_status()
            recs_pf = [
                json.loads(ln)
                for ln in r_ef.text.splitlines()
                if ln.strip() and '"mucape"' in ln
            ]
            recs_pf = [r for r in recs_pf if r.get("param") == "mucape"]

            # Opcionalmente busca o controle em oper-fc
            url_op = _url_ecmwf(ciclo, "oper", "fc", passo)
            async with semaforo:
                r_op = await requisitar_com_retry(cli, "GET", f"{url_op}.index", atraso_retry_s=atraso_retry_s)
            recs_cf: list[dict[str, object]] = []
            if r_op.status_code == 200:
                recs_cf = [
                    r
                    for r in (json.loads(ln) for ln in r_op.text.splitlines() if ln.strip() and '"mucape"' in ln)
                    if r.get("param") == "mucape"
                ]

            async def _baixar_rec(url_g: str, rec: dict[str, object]) -> np.ndarray:
                ini = int(rec["_offset"])  # type: ignore[arg-type]
                fim = ini + int(rec["_length"]) - 1  # type: ignore[arg-type]
                async with semaforo:
                    dados_b = await _requisitar_range_bytes(
                        cli, url_g, ini, fim, atraso_retry_s, tolerar_404_publicacao=True
                    )
                return await asyncio.to_thread(_decodificar_grib2_pontos, dados_b, 0, todas)

            tarefas = [
                *(_baixar_rec(f"{url_op}.grib2", r) for r in recs_cf),
                *(_baixar_rec(f"{url_ef}.grib2", r) for r in recs_pf),
            ]
            vetores = await asyncio.gather(*tarefas)
            return passo, list(vetores)

        try:
            resultados = await asyncio.gather(*(_coletar_passo(p) for p in passos_horas))
        except _RodadaEmPublicacao:
            return {"fonte_id": "ecmwf_ifs025_ensemble_cape", "status": "rodada_indisponivel"}

    validos = [(p, vets) for p, vets in resultados if vets]
    max_m = max(len(vets) for _, vets in validos)
    cape = np.full((max_m, len(validos), len(todas)), np.nan, dtype=np.float32)
    for t_i, (_, vets) in enumerate(validos):
        for m_i, v in enumerate(vets):
            cape[m_i, t_i, :] = v

    valid_s = np.array([init_ts + p * 3600 for p, _ in validos], dtype=np.int64)
    chaves = publicar_parquets_ensemble_r2(
        fonte_id="ecmwf_ifs025_ensemble_cape",
        cels_pub=cels_pub,
        cels_cal=cels_cal,
        init_ts=init_ts,
        avail_ts=int(ref_agora.timestamp()),
        valid_s=valid_s,
        cliente_r2=cliente_r2,
        cape_jkg=cape,
    )
    return {"fonte_id": "ecmwf_ifs025_ensemble_cape", "status": "ok", "init_ts": init_ts, "chaves": chaves}


async def coletar_ecmwf_ifs_ens_12z_open_data(
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    url_base: str = URL_ECMWF_GCS_PADRAO,
    passos_horas: tuple[int, ...] = PASSOS_ECMWF_PADRAO,
    passo_sentinela: int = HORIZONTE_ANALISE_HORAS,
    agora: datetime | None = None,
    atraso_retry_s: float = 0.4,
    concorrencia: int = 32,
) -> dict[str, object]:
    """Coleta o ciclo diário `12Z` completo do ECMWF IFS-ENS (51 membros) no GCS `ecmwf-open-data`.

    Complementa o ciclo `00Z` do Dynamical.org para rejuvenescer em `12 h` a previsão das `19h BRT`,
    extraindo via HTTP Range coalescido `tp`, `2t`, `2d`, `10u`, `10v` e `ssrd` e diferenciando
    acumulados membro a membro (`m_idx = 0` para controle `oper-fc`, `1..50` para `enfo-ef`).
    """
    ref_agora = agora or datetime.now(tz=UTC)
    base = url_base.rstrip("/")
    cels_pub, cels_cal = deduplicar_celulas_grade_regular(
        pontos_publicos, pontos_calibracao, 0.25, ny=721, nx=1440
    )
    todas = [*cels_pub, *cels_cal]
    if not todas:
        return {"fonte_id": "ecmwf_ifs025_ensemble_12z", "status": "sem_pontos"}

    def _url_ecmwf(ciclo: datetime, stream: str, sufixo: str, passo: int) -> str:
        ymd = ciclo.strftime("%Y%m%d")
        hh = ciclo.strftime("%H")
        return f"{base}/{ymd}/{hh}z/ifs/0p25/{stream}/{ymd}{hh}0000-{passo}h-{stream}-{sufixo}"

    ciclos_12z = [c for c in gerar_ciclos_candidatos_utc(ref_agora, horas_janela=36) if c.hour == 12]
    semaforo = asyncio.Semaphore(concorrencia)
    async with httpx.AsyncClient(
        timeout=60.0,
        limits=httpx.Limits(max_connections=concorrencia + 8, max_keepalive_connections=concorrencia),
    ) as cli:
        ciclo = await _descobrir_rodada_por_head(
            cli,
            ref_agora,
            lambda c: (
                f"{_url_ecmwf(c, 'enfo', 'ef', passo_sentinela)}.index",
                f"{_url_ecmwf(c, 'enfo', 'ef', passo_sentinela)}.grib2",
            ),
            atraso_retry_s,
            ciclos=ciclos_12z,
        )
        if ciclo is None:
            return {"fonte_id": "ecmwf_ifs025_ensemble_12z", "status": "rodada_indisponivel"}
        init_ts = int(ciclo.timestamp())
        if init_ts <= ultimo_init_ts:
            return {"fonte_id": "ecmwf_ifs025_ensemble_12z", "status": "sem_rodada_nova", "init_ts": init_ts}

        async def _baixar_arquivo_recs(
            url_grib: str,
            registros: list[tuple[int, str, int, int]],
        ) -> list[tuple[int, str, np.ndarray]]:
            if not registros:
                return []
            blocos = coalescer_faixas_bytes([(ini, fim) for _, _, ini, fim in registros])

            async def _buscar_bloco(b_ini: int, b_fim: int | None) -> bytes:
                async with semaforo:
                    return await _requisitar_range_bytes(
                        cli, url_grib, b_ini, b_fim, atraso_retry_s, tolerar_404_publicacao=True
                    )

            buffers = await asyncio.gather(*(_buscar_bloco(bi, bf) for bi, bf in blocos))

            def _decodificar_lote() -> list[tuple[int, str, np.ndarray]]:
                saida_loc: list[tuple[int, str, np.ndarray]] = []
                for m_idx, param, ini, _ in registros:
                    for (b_ini, b_fim), buf in zip(blocos, buffers, strict=True):
                        if ini >= b_ini and (b_fim is None or ini <= b_fim):
                            saida_loc.append((m_idx, param, _decodificar_grib2_pontos(buf, ini - b_ini, todas)))
                            break
                return saida_loc

            return await asyncio.to_thread(_decodificar_lote)

        def _extrair_registros_index(
            texto: str,
            m_idx_fixo: int | None,
        ) -> list[tuple[int, str, int, int]]:
            registros: list[tuple[int, str, int, int]] = []
            for rec in (json.loads(ln) for ln in texto.splitlines() if ln.strip()):
                param = str(rec.get("param", ""))
                if param in PARAMS_ECMWF_ENS_12Z:
                    ini = int(rec["_offset"])
                    fim = ini + int(rec["_length"]) - 1
                    m_idx = int(rec["number"]) if m_idx_fixo is None else m_idx_fixo
                    registros.append((m_idx, param, ini, fim))
            return registros

        async def _coletar_passo(passo: int) -> tuple[int, list[tuple[int, str, np.ndarray]]]:
            url_ef = _url_ecmwf(ciclo, "enfo", "ef", passo)
            async with semaforo:
                r_ef = await requisitar_com_retry(cli, "GET", f"{url_ef}.index", atraso_retry_s=atraso_retry_s)
            if r_ef.status_code == 404:
                return passo, []
            r_ef.raise_for_status()
            regs_ef = _extrair_registros_index(r_ef.text, m_idx_fixo=None)

            url_op = _url_ecmwf(ciclo, "oper", "fc", passo)
            async with semaforo:
                r_op = await requisitar_com_retry(cli, "GET", f"{url_op}.index", atraso_retry_s=atraso_retry_s)
            regs_op = _extrair_registros_index(r_op.text, m_idx_fixo=0) if r_op.status_code == 200 else []

            res_op, res_ef = await asyncio.gather(
                _baixar_arquivo_recs(f"{url_op}.grib2", regs_op),
                _baixar_arquivo_recs(f"{url_ef}.grib2", regs_ef),
            )
            return passo, [*res_op, *res_ef]

        try:
            resultados = await asyncio.gather(*(_coletar_passo(p) for p in passos_horas))
        except _RodadaEmPublicacao:
            return {"fonte_id": "ecmwf_ifs025_ensemble_12z", "status": "rodada_indisponivel"}

    validos = sorted(((p, itens) for p, itens in resultados if itens), key=lambda x: x[0])
    max_m = max(m_idx for _, itens in validos for m_idx, _, _ in itens) + 1
    n_t, n_c = len(validos), len(todas)

    tp_acum = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)
    ssrd_acum = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)
    temp = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)
    orvalho = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)
    u10 = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)
    v10 = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)

    for t_i, (_, itens) in enumerate(validos):
        for m_idx, param, vet in itens:
            if param == "tp":
                tp_acum[m_idx, t_i, :] = vet
            elif param == "2t":
                temp[m_idx, t_i, :] = vet - np.float32(273.15)
            elif param == "2d":
                orvalho[m_idx, t_i, :] = vet - np.float32(273.15)
            elif param == "10u":
                u10[m_idx, t_i, :] = vet
            elif param == "10v":
                v10[m_idx, t_i, :] = vet
            elif param == "ssrd":
                ssrd_acum[m_idx, t_i, :] = vet

    # Diferencia acumulados desde step=0 membro a membro: tp (m -> mm) e ssrd (J/m² -> W/m²)
    chuva = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)
    radiacao = np.full((max_m, n_t, n_c), np.nan, dtype=np.float32)
    passos_ord = [p for p, _ in validos]
    for t_i, p_h in enumerate(passos_ord):
        if p_h == 0:
            chuva[:, t_i, :] = np.where(np.isfinite(tp_acum[:, t_i, :]), np.float32(0.0), np.float32(np.nan))
            continue
        dt_s = float((p_h - passos_ord[t_i - 1]) * 3600) if t_i > 0 else float(p_h * 3600)
        tp_ant = tp_acum[:, t_i - 1, :] if t_i > 0 else np.zeros((max_m, n_c), dtype=np.float32)
        tp_ant_limpo = np.where(np.isfinite(tp_ant), tp_ant, np.float32(0.0))
        inc_mm = (tp_acum[:, t_i, :] - tp_ant_limpo) * np.float32(1000.0)
        chuva[:, t_i, :] = sanitizar_variavel_open_meteo("precipitation", inc_mm)

        ss_ant = ssrd_acum[:, t_i - 1, :] if t_i > 0 else np.zeros((max_m, n_c), dtype=np.float32)
        ss_ant_limpo = np.where(np.isfinite(ss_ant), ss_ant, np.float32(0.0))
        wm2 = (ssrd_acum[:, t_i, :] - ss_ant_limpo) / np.float32(dt_s)
        radiacao[:, t_i, :] = sanitizar_variavel_open_meteo("shortwave_radiation", wm2)

    vento = np.hypot(u10, v10) * np.float32(3.6)
    valid_s = np.array([init_ts + p * 3600 for p in passos_ord], dtype=np.int64)
    chaves = publicar_parquets_ensemble_r2(
        fonte_id="ecmwf_ifs025_ensemble_12z",
        cels_pub=cels_pub,
        cels_cal=cels_cal,
        init_ts=init_ts,
        avail_ts=int(ref_agora.timestamp()),
        valid_s=valid_s,
        cliente_r2=cliente_r2,
        chuva_mm=chuva,
        temp_c=temp,
        ponto_orvalho_c=orvalho,
        vento_kmh=vento,
        radiacao_solar_wm2=radiacao,
    )
    return {"fonte_id": "ecmwf_ifs025_ensemble_12z", "status": "ok", "init_ts": init_ts, "chaves": chaves}


async def coletar_ukmo_mogreps_open_data(
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    url_base: str = URL_UKMO_MOGREPS_S3_PADRAO,
    passos_precip_1h: tuple[int, ...] = PASSOS_UKMO_PRECIP_1H_PADRAO,
    passos_precip_3h: tuple[int, ...] = PASSOS_UKMO_PRECIP_3H_PADRAO,
    passos_estado: tuple[int, ...] = PASSOS_UKMO_ESTADO_PADRAO,
    passo_sentinela: int = HORIZONTE_ANALISE_HORAS,
    agora: datetime | None = None,
    atraso_retry_s: float = 0.4,
    concorrencia: int = 16,
) -> dict[str, object]:
    """Coleta Met Office MOGREPS-G (18 membros, NetCDF4/HDF5) direto do AWS Open Data."""
    ref_agora = agora or datetime.now(tz=UTC)
    base = url_base.rstrip("/")
    cels_pub, cels_cal = deduplicar_celulas_grade_regular(
        pontos_publicos, pontos_calibracao, 0.2, ny=901, nx=1800
    )
    todas = [*cels_pub, *cels_cal]
    if not todas:
        return {"fonte_id": "ukmo_global_ensemble_20km", "status": "sem_pontos"}

    def _url_nc(ciclo: datetime, passo_h: int, sufixo: str) -> str:
        val_dt = ciclo + timedelta(hours=passo_h)
        return (
            f"{base}/global-ensemble/{ciclo.year:04d}/{ciclo.month:02d}/{ciclo.day:02d}/"
            f"T{ciclo.hour:02d}00Z/{val_dt.strftime('%Y%m%dT%H%MZ')}-PT{passo_h:04d}H00M-{sufixo}"
        )

    semaforo = asyncio.Semaphore(concorrencia)
    async with httpx.AsyncClient(
        timeout=60.0,
        limits=httpx.Limits(max_connections=concorrencia + 4, max_keepalive_connections=concorrencia),
    ) as cli:
        ciclo = await _descobrir_rodada_por_head(
            cli,
            ref_agora,
            lambda c: _url_nc(c, passo_sentinela, "temperature_at_screen_level.nc"),
            atraso_retry_s,
        )
        if ciclo is None:
            return {"fonte_id": "ukmo_global_ensemble_20km", "status": "rodada_indisponivel"}
        init_ts = int(ciclo.timestamp())
        if init_ts <= ultimo_init_ts:
            return {"fonte_id": "ukmo_global_ensemble_20km", "status": "sem_rodada_nova", "init_ts": init_ts}

        async def _baixar_var(passo_h: int, sufixo: str, nome_ds: str, campo: str) -> tuple[str, int, np.ndarray | None]:
            url = _url_nc(ciclo, passo_h, sufixo)
            async with semaforo:
                resp = await requisitar_com_retry(cli, "GET", url, atraso_retry_s=atraso_retry_s)
            if resp.status_code == 404:
                return campo, passo_h, None
            resp.raise_for_status()
            mat = await asyncio.to_thread(_decodificar_netcdf_mogreps_pontos, resp.content, nome_ds, todas)
            return campo, passo_h, mat

        tarefas = [
            *(_baixar_var(p, "precipitation_accumulation-PT01H.nc", "lwe_thickness_of_precipitation_amount", "chuva") for p in passos_precip_1h),
            *(_baixar_var(p, "precipitation_accumulation-PT03H.nc", "lwe_thickness_of_precipitation_amount", "chuva") for p in passos_precip_3h),
            *(_baixar_var(p, "temperature_at_screen_level.nc", "air_temperature", "temp") for p in passos_estado),
            *(_baixar_var(p, "relative_humidity_at_screen_level.nc", "relative_humidity", "ur") for p in passos_estado),
            *(_baixar_var(p, "wind_speed_at_10m.nc", "wind_speed", "vento") for p in passos_estado),
            *(_baixar_var(p, "CAPE_surface.nc", "atmosphere_convective_available_potential_energy_wrt_surface", "cape") for p in passos_estado),
        ]
        brutos = await asyncio.gather(*tarefas)

    por_campo: dict[str, dict[int, np.ndarray]] = {k: {} for k in ("chuva", "temp", "ur", "vento", "cape")}
    passos_presentes: set[int] = set()
    n_m = 0
    for campo, passo_h, mat in brutos:
        if mat is not None:
            por_campo[campo][passo_h] = mat
            passos_presentes.add(passo_h)
            n_m = max(n_m, mat.shape[0])

    passos_ord = sorted(passos_presentes)
    n_t, n_c = len(passos_ord), len(todas)

    def _montar_tensor(campo: str, escala: float = 1.0, desloc: float = 0.0) -> np.ndarray:
        out = np.full((n_m, n_t, n_c), np.nan, dtype=np.float32)
        for t_i, p in enumerate(passos_ord):
            mat = por_campo[campo].get(p)
            if mat is not None:
                out[: mat.shape[0], t_i, :] = mat * np.float32(escala) + np.float32(desloc)
        return out

    valid_s = np.array([init_ts + p * 3600 for p in passos_ord], dtype=np.int64)
    chaves = publicar_parquets_ensemble_r2(
        fonte_id="ukmo_global_ensemble_20km",
        cels_pub=cels_pub,
        cels_cal=cels_cal,
        init_ts=init_ts,
        avail_ts=int(ref_agora.timestamp()),
        valid_s=valid_s,
        cliente_r2=cliente_r2,
        chuva_mm=_montar_tensor("chuva", escala=1000.0),
        temp_c=_montar_tensor("temp", desloc=-273.15),
        umidade_relativa_pct=_montar_tensor("ur", escala=100.0),
        vento_kmh=_montar_tensor("vento", escala=3.6),
        cape_jkg=_montar_tensor("cape"),
    )
    return {"fonte_id": "ukmo_global_ensemble_20km", "status": "ok", "init_ts": init_ts, "chaves": chaves}


async def coletar_fonte_ensemble_open_data(
    fonte_id: str,
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    url_aigefs_s3: str = URL_AIGEFS_S3_PADRAO,
    url_gefs_s3: str = URL_GEFS_S3_PADRAO,
    url_ecmwf_gcs: str = URL_ECMWF_GCS_PADRAO,
    url_ukmo_mogreps_s3: str = URL_UKMO_MOGREPS_S3_PADRAO,
    agora: datetime | None = None,
    atraso_retry_s: float = 0.4,
) -> dict[str, object]:
    """Despacha a coleta direta Open Data pelo identificador canônico da fonte."""
    if fonte_id == "ncep_aigefs025":
        return await coletar_aigefs_open_data(
            ultimo_init_ts, pontos_publicos, pontos_calibracao, cliente_r2, url_base=url_aigefs_s3, agora=agora, atraso_retry_s=atraso_retry_s
        )
    if fonte_id == "ncep_gefs025_cape":
        return await coletar_gefs_cape_open_data(
            ultimo_init_ts, pontos_publicos, pontos_calibracao, cliente_r2, url_base=url_gefs_s3, agora=agora, atraso_retry_s=atraso_retry_s
        )
    if fonte_id == "ecmwf_ifs025_ensemble_cape":
        return await coletar_ecmwf_cape_open_data(
            ultimo_init_ts, pontos_publicos, pontos_calibracao, cliente_r2, url_base=url_ecmwf_gcs, agora=agora, atraso_retry_s=atraso_retry_s
        )
    if fonte_id == "ecmwf_ifs025_ensemble_12z":
        return await coletar_ecmwf_ifs_ens_12z_open_data(
            ultimo_init_ts, pontos_publicos, pontos_calibracao, cliente_r2, url_base=url_ecmwf_gcs, agora=agora, atraso_retry_s=atraso_retry_s
        )
    if fonte_id == "ukmo_global_ensemble_20km":
        return await coletar_ukmo_mogreps_open_data(
            ultimo_init_ts, pontos_publicos, pontos_calibracao, cliente_r2, url_base=url_ukmo_mogreps_s3, agora=agora, atraso_retry_s=atraso_retry_s
        )
    raise ValueError(f"Fonte ensemble Open Data desconhecida: {fonte_id}")
