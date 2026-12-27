# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor assíncrono de rodadas isoladas do Open-Meteo AWS S3 (`s3://openmeteo/data_run/`).

Utiliza `OmFileReaderAsync` acoplado a um adaptador leve `HttpxRangeFs` (HTTP Range direto com
Keep-Alive e cache *single-flight* por arquivo para deduplicar leituras repetidas da LUT do `.om`),
preservando `reference_time_utc` e `created_at_utc` exatos de `meta.json` e gravando Parquet
comprimido (`zstd`) particionado por `(modelo, dia)`.
"""

from __future__ import annotations

import asyncio
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from omfiles import OmFileReaderAsync

from aresta_pipelines.configuracao import (
    DIR_PARQUET_MALHA,
    DIR_PARQUET_PREVISOES,
    HORIZONTE_ANALISE_HORAS,
    MAPA_MODELOS_OPEN_METEO,
    URL_OPENMETEO_S3,
)

_NS_S3 = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


class HttpxRangeFs:
    """Adaptador assíncrono (`_size`, `_info`, `_cat_file`) sobre `httpx.AsyncClient`.

    Usa um cache de blocos alinhados (*read-ahead* de `tamanho_bloco` bytes, padrão `64 KiB`)
    com deduplicação *single-flight*: como `OmFileReaderAsync` emite múltiplos pedidos seriais de
    ~0,5–2 KB para chunks contíguos da mesma linha e entradas da LUT, cada bloco de 64 KiB absorve
    dezenas de chamadas em RAM (0 ms) e reduz o total de round-trips HTTP em 10×–30×.
    """

    def __init__(
        self,
        cliente: httpx.AsyncClient,
        semaforo: asyncio.Semaphore,
        tamanho_bloco: int = 65_536,
    ):
        self._cliente = cliente
        self._semaforo = semaforo
        self._tamanho_bloco = tamanho_bloco
        self._tamanho: int | None = None
        self._blocos: dict[int, asyncio.Task[bytes]] = {}
        self.bytes_lidos: int = 0
        self.requisicoes: int = 0

    async def _size(self, path: str, **kwargs) -> int:
        if self._tamanho is not None:
            return self._tamanho
        async with self._semaforo:
            for tentativa in range(4):
                try:
                    resp = await self._cliente.head(path)
                    if resp.status_code == 404:
                        raise FileNotFoundError(path)
                    if resp.status_code in (429, 500, 502, 503, 504) and tentativa < 3:
                        await asyncio.sleep(0.4 * (tentativa + 1))
                        continue
                    resp.raise_for_status()
                    self._tamanho = int(resp.headers["content-length"])
                    return self._tamanho
                except httpx.HTTPError:
                    if tentativa == 3:
                        raise
                    await asyncio.sleep(0.4 * (tentativa + 1))
        raise RuntimeError(f"Falha ao obter tamanho de {path}")

    async def _info(self, path: str, **kwargs) -> dict[str, object]:
        return {"size": await self._size(path), "type": "file"}

    async def _buscar_range_http(self, path: str, start: int, end: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end - 1}"}
        async with self._semaforo:
            for tentativa in range(4):
                try:
                    resp = await self._cliente.get(path, headers=headers)
                    if resp.status_code == 404:
                        raise FileNotFoundError(path)
                    if resp.status_code in (429, 500, 502, 503, 504) and tentativa < 3:
                        await asyncio.sleep(0.4 * (tentativa + 1))
                        continue
                    resp.raise_for_status()
                    self.requisicoes += 1
                    self.bytes_lidos += len(resp.content)
                    return resp.content
                except httpx.HTTPError:
                    if tentativa == 3:
                        raise
                    await asyncio.sleep(0.4 * (tentativa + 1))
        raise RuntimeError(f"Falha HTTP Range em {path} [{start}:{end}]")

    async def _obter_bloco(self, path: str, idx_bloco: int, tamanho_arq: int) -> bytes:
        tarefa = self._blocos.get(idx_bloco)
        if tarefa is None:
            b_ini = idx_bloco * self._tamanho_bloco
            b_fim = min(tamanho_arq, b_ini + self._tamanho_bloco)
            tarefa = asyncio.create_task(self._buscar_range_http(path, b_ini, b_fim))
            self._blocos[idx_bloco] = tarefa
        return await tarefa

    async def _cat_file(
        self,
        path: str,
        start: int | None = None,
        end: int | None = None,
        **kwargs,
    ) -> bytes:
        tamanho_arq = await self._size(path)
        s = 0 if start is None else max(0, start)
        e = tamanho_arq if end is None else min(tamanho_arq, end)
        if s >= e:
            return b""
        # Leituras muito grandes vão direto sem poluir o cache de blocos
        if (e - s) > self._tamanho_bloco * 4:
            return await self._buscar_range_http(path, s, e)

        b0 = s // self._tamanho_bloco
        b1 = (e - 1) // self._tamanho_bloco
        if b0 == b1:
            bloco = await self._obter_bloco(path, b0, tamanho_arq)
            off = s - b0 * self._tamanho_bloco
            return bloco[off : off + (e - s)]

        blocos = await asyncio.gather(
            *(self._obter_bloco(path, b, tamanho_arq) for b in range(b0, b1 + 1))
        )
        partes: list[bytes] = []
        for idx, bloco in zip(range(b0, b1 + 1), blocos, strict=True):
            b_ini = idx * self._tamanho_bloco
            rec_ini = max(0, s - b_ini)
            rec_fim = min(len(bloco), e - b_ini)
            partes.append(bloco[rec_ini:rec_fim])
        return b"".join(partes)


def agrupar_faixas_por_chunk(
    indices_x: list[int],
    chunk_x: int,
    gap_max_chunks: int = 2,
) -> list[tuple[int, int, list[int]]]:
    """Agrupa índices ordenados `idx_x` em faixas `[x_ini, x_fim]` com posições originais."""
    if not indices_x:
        return []
    ordem = sorted(range(len(indices_x)), key=lambda i: indices_x[i])
    faixas: list[tuple[int, int, list[int]]] = []
    ini = indices_x[ordem[0]]
    fim = ini
    posicoes = [ordem[0]]

    for pos in ordem[1:]:
        x = indices_x[pos]
        chunk_fim = fim // max(1, chunk_x)
        chunk_novo = x // max(1, chunk_x)
        if chunk_novo - chunk_fim <= gap_max_chunks:
            fim = x
            posicoes.append(pos)
        else:
            faixas.append((ini, fim, posicoes))
            ini = x
            fim = x
            posicoes = [pos]
    faixas.append((ini, fim, posicoes))
    return faixas


async def listar_rodadas_dia_s3(
    cliente: httpx.AsyncClient,
    modelo_id: str,
    dia: date,
) -> list[str]:
    """Lista os prefixos de rodadas (`0000Z`, `0600Z`, `1200Z`, `1800Z`) disponíveis no S3."""
    prefixo = f"data_run/{modelo_id}/{dia.year:04d}/{dia.month:02d}/{dia.day:02d}/"
    url = f"{URL_OPENMETEO_S3}/?list-type=2&prefix={prefixo}&delimiter=/"
    for tentativa in range(4):
        try:
            resp = await cliente.get(url)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            return sorted(
                el.text.rstrip("/").split("/")[-1]
                for el in root.findall("s3:CommonPrefixes/s3:Prefix", _NS_S3)
                if el.text
            )
        except httpx.HTTPError:
            if tentativa == 3:
                raise
            await asyncio.sleep(0.5 * (tentativa + 1))
    return []


async def _ler_variavel_om(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    url_om: str,
    eh_grade_1d: bool,
    celulas_por_y: dict[int, tuple[list[int], list[int]]],
    n_celulas: int,
    n_passos: int,
    gap_max_chunks: int,
) -> tuple[np.ndarray | None, int]:
    """Lê uma única variável `.om` para todas as células usando HTTP Range deduplicado."""
    fs_local = HttpxRangeFs(cliente, semaforo)
    try:
        reader = await OmFileReaderAsync.from_fsspec(fs_local, url_om)
    except FileNotFoundError:
        return None, 0
    except RuntimeError as exc:
        if "404" in str(exc) or "FileNotFoundError" in str(exc):
            return None, 0
        raise

    try:
        shape = reader.shape
        chunks = reader.chunks
        n_t = min(n_passos, int(shape[-1]))
        chunk_x = int(chunks[1]) if len(chunks) >= 2 else 16
        saida = np.full((n_celulas, n_t), np.nan, dtype=np.float32)

        async def _buscar_faixa(
            y: int, x_ini: int, x_fim: int, xs_sub: list[int], pos_orig: list[int]
        ) -> None:
            if eh_grade_1d:
                bloco = await reader.read_array(
                    (slice(0, 1), slice(x_ini, x_fim + 1), slice(0, n_t))
                )
            else:
                bloco = await reader.read_array(
                    (slice(y, y + 1), slice(x_ini, x_fim + 1), slice(0, n_t))
                )
            rel = [x - x_ini for x in xs_sub]
            saida[pos_orig, :] = bloco[0, rel, :]

        tarefas = []
        for y, (xs_y, pos_y) in celulas_por_y.items():
            faixas = agrupar_faixas_por_chunk(xs_y, chunk_x, gap_max_chunks=gap_max_chunks)
            for x_ini, x_fim, idxs_locais in faixas:
                xs_sub = [xs_y[i] for i in idxs_locais]
                pos_orig = [pos_y[i] for i in idxs_locais]
                tarefas.append(_buscar_faixa(y, x_ini, x_fim, xs_sub, pos_orig))

        await asyncio.gather(*tarefas)
        return saida, fs_local.bytes_lidos
    finally:
        reader.close()


async def coletar_dia_open_meteo(
    modelo_id: str,
    dia: date,
    horizonte_horas: int = HORIZONTE_ANALISE_HORAS,
    caminho_celulas: Path | None = None,
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
    concorrencia_ranges: int = 64,
    rodadas_filtro: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Baixa todas as rodadas de `dia` de um modelo em `s3://openmeteo/data_run/` para Parquet."""
    spec = MAPA_MODELOS_OPEN_METEO[modelo_id]
    eh_grade_1d = spec.tipo_grade in ("ecmwf_o1280", "icon_icosaedrica")

    base = dir_saida or (DIR_PARQUET_PREVISOES / "open_meteo" / f"modelo={modelo_id}")
    pasta = base / f"ano={dia.year:04d}" / f"mes={dia.month:02d}" / f"dia={dia.day:02d}"
    arq_saida = pasta / "dados.parquet"

    if not sobrescrever and arq_saida.exists():
        return {
            "modelo_id": modelo_id,
            "dia": dia.isoformat(),
            "status": "ja_existente",
            "tamanho_bytes": arq_saida.stat().st_size,
        }

    arq_cel = caminho_celulas or (DIR_PARQUET_MALHA / "celulas_por_modelo" / f"{modelo_id}.parquet")
    df_cel = pl.read_parquet(arq_cel).sort(["idx_y", "idx_x"])
    celula_ids = df_cel["celula_id"].to_list()
    ys = df_cel["idx_y"].to_list()
    xs = df_cel["idx_x"].to_list()
    n_cel = len(celula_ids)

    celulas_por_y: dict[int, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for pos, (y, x) in enumerate(zip(ys, xs, strict=True)):
        celulas_por_y[y][0].append(x)
        celulas_por_y[y][1].append(pos)

    if spec.tipo_grade == "icon_icosaedrica":
        gap_chunks = 10
    elif spec.tipo_grade == "ecmwf_o1280" or modelo_id in ("ncep_gfs013", "ukmo_global_deterministic_10km"):
        gap_chunks = 12
    else:
        gap_chunks = 20  # Em grades 0,15°–0,50°, coalescer a linha do Brasil inteiro usa 1 req/linha!

    limites = httpx.Limits(
        max_connections=concorrencia_ranges + 12,
        max_keepalive_connections=concorrencia_ranges,
    )
    bytes_rede_total = 0

    async with httpx.AsyncClient(timeout=45.0, limits=limites) as cliente:
        rodadas = await listar_rodadas_dia_s3(cliente, modelo_id, dia)
        if rodadas_filtro is not None:
            rodadas = [r for r in rodadas if r in rodadas_filtro]
        if not rodadas:
            return {
                "modelo_id": modelo_id,
                "dia": dia.isoformat(),
                "status": "sem_rodadas",
                "rodadas": 0,
            }

        semaforo = asyncio.Semaphore(concorrencia_ranges)
        dfs_rodadas: list[pl.DataFrame] = []
        latencias_h: list[float] = []
        vars_encontradas_ultima: list[str] = []

        for run in rodadas:
            url_run = (
                f"{URL_OPENMETEO_S3}/data_run/{modelo_id}/"
                f"{dia.year:04d}/{dia.month:02d}/{dia.day:02d}/{run}"
            )
            resp_meta = await cliente.get(f"{url_run}/meta.json")
            if resp_meta.status_code == 404:
                continue
            resp_meta.raise_for_status()
            meta = resp_meta.json()

            ref_dt = datetime.fromisoformat(meta["reference_time"])
            created_dt = datetime.fromisoformat(meta["created_at"])
            latencias_h.append(round((created_dt - ref_dt).total_seconds() / 3600.0, 2))

            valid_dts_all = [
                datetime.fromisoformat(v if len(v) > 17 else v.replace("Z", ":00Z"))
                for v in meta.get("valid_times", [])
            ]
            if not valid_dts_all:
                continue

            n_passos_alvo = sum(
                1
                for dt_v in valid_dts_all
                if (dt_v - ref_dt).total_seconds() <= horizonte_horas * 3600.0
            )
            if n_passos_alvo == 0:
                continue

            resultados_vars = await asyncio.gather(
                *(
                    _ler_variavel_om(
                        cliente=cliente,
                        semaforo=semaforo,
                        url_om=f"{url_run}/{var}.om",
                        eh_grade_1d=eh_grade_1d,
                        celulas_por_y=celulas_por_y,
                        n_celulas=n_cel,
                        n_passos=n_passos_alvo,
                        gap_max_chunks=gap_chunks,
                    )
                    for var in spec.variaveis
                )
            )

            matrizes: dict[str, np.ndarray] = {}
            for var, (mat, nbytes) in zip(spec.variaveis, resultados_vars, strict=True):
                bytes_rede_total += nbytes
                if mat is not None:
                    matrizes[var] = mat

            if not matrizes:
                continue
            vars_encontradas_ultima = sorted(matrizes.keys())

            n_t_real = min(m.shape[1] for m in matrizes.values())
            if n_t_real == len(valid_dts_all) - 1:
                valid_usados = valid_dts_all[1 : 1 + n_t_real]
            else:
                valid_usados = valid_dts_all[:n_t_real]

            lead_h_list = [
                round((dt_v - ref_dt).total_seconds() / 3600.0) for dt_v in valid_usados
            ]
            valid_us_arr = np.array(
                [int(dt_v.timestamp() * 1_000_000) for dt_v in valid_usados],
                dtype=np.int64,
            )
            ref_us = int(ref_dt.timestamp() * 1_000_000)
            created_us = int(created_dt.timestamp() * 1_000_000)

            total_rows = n_cel * n_t_real
            colunas: dict[str, object] = {
                "reference_time_utc": pl.Series(
                    np.full(total_rows, ref_us, dtype=np.int64)
                ).cast(pl.Datetime("us", "UTC")),
                "created_at_utc": pl.Series(
                    np.full(total_rows, created_us, dtype=np.int64)
                ).cast(pl.Datetime("us", "UTC")),
                "valid_time_utc": pl.Series(np.tile(valid_us_arr, n_cel)).cast(
                    pl.Datetime("us", "UTC")
                ),
                "lead_hours": pl.Series(
                    np.tile(np.array(lead_h_list, dtype=np.int16), n_cel),
                    dtype=pl.Int16,
                ),
                "celula_id": pl.Series(np.repeat(celula_ids, n_t_real), dtype=pl.String),
            }

            for var, mat in matrizes.items():
                vec = np.ascontiguousarray(mat[:, :n_t_real]).ravel()
                if var in ("precipitation", "rain", "showers"):
                    vec = np.where(np.isfinite(vec) & (vec < 0), np.float32(0.0), vec)
                colunas[var] = pl.Series(vec, dtype=pl.Float32)

            dfs_rodadas.append(pl.DataFrame(colunas))

    if not dfs_rodadas:
        return {
            "modelo_id": modelo_id,
            "dia": dia.isoformat(),
            "status": "vazio",
            "rodadas": 0,
        }

    df_dia = pl.concat(dfs_rodadas, how="diagonal_relaxed")
    pasta.mkdir(parents=True, exist_ok=True)
    tmp = pasta / "dados.parquet.tmp"
    df_dia.write_parquet(tmp, compression="zstd", compression_level=5)
    tmp.replace(arq_saida)

    return {
        "modelo_id": modelo_id,
        "dia": dia.isoformat(),
        "status": "ok",
        "rodadas": len(dfs_rodadas),
        "rodadas_utc": rodadas,
        "latencias_h": latencias_h,
        "variaveis": len(vars_encontradas_ultima),
        "celulas": n_cel,
        "total_linhas": df_dia.height,
        "bytes_rede_mb": round(bytes_rede_total / 1e6, 2),
        "tamanho_bytes": arq_saida.stat().st_size,
    }
