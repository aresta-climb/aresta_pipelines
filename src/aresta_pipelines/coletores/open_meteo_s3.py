# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor assíncrono de rodadas isoladas do Open-Meteo AWS S3 (`s3://openmeteo/data_run/`).

Utiliza `OmFileReaderAsync` acoplado ao adaptador `HttpxRangeFs` (HTTP Range direto com
Keep-Alive e cache de blocos alinhados de `64 KiB` *single-flight*), preservando
`reference_time_utc` e `created_at_utc` exatos de `meta.json` e gravando Parquet (`zstd`)
particionado por `(modelo, dia)`.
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

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.configuracao import (
    DIR_PARQUET_MALHA,
    DIR_PARQUET_PREVISOES,
    HORIZONTE_ANALISE_HORAS,
    MAPA_MODELOS_OPEN_METEO,
    URL_OPENMETEO_S3,
    DefinicaoModeloOpenMeteo,
)

_NS_S3 = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
LIMITE_MAX_RADIACAO_SOLAR_WM2 = 1400.0
_VARIAVEIS_CHUVA_NAO_NEGATIVA: frozenset[str] = frozenset({"precipitation", "rain", "showers"})
_VARIAVEIS_RADIACAO_SOLAR: frozenset[str] = frozenset(
    {"shortwave_radiation", "direct_radiation", "diffuse_radiation"}
)


def sanitizar_variavel_open_meteo(variavel: str, valores: np.ndarray) -> np.ndarray:
    """Aplica limites físicos na ingestão Open-Meteo (chuva >= 0 e radiação em `[0, 1400] W/m²`)."""
    arr = np.asarray(valores, dtype=np.float32)
    if variavel in _VARIAVEIS_CHUVA_NAO_NEGATIVA:
        return np.where(np.isfinite(arr) & (arr < 0.0), np.float32(0.0), arr)
    if variavel in _VARIAVEIS_RADIACAO_SOLAR:
        arr = np.where(np.isfinite(arr) & (arr < 0.0), np.float32(0.0), arr)
        return np.where(
            np.isfinite(arr) & (arr > LIMITE_MAX_RADIACAO_SOLAR_WM2),
            np.float32(np.nan),
            arr,
        )
    return arr


class HttpxRangeFs:
    """Adaptador assíncrono (`_size`, `_info`, `_cat_file`) sobre `httpx.AsyncClient`.

    Usa cache de blocos alinhados (*read-ahead* de `tamanho_bloco` bytes) com deduplicação
    *single-flight*, absorvendo dezenas de pedidos contíguos de chunks/LUT em RAM.
    """

    def __init__(
        self,
        cliente: httpx.AsyncClient,
        semaforo: asyncio.Semaphore,
        tamanho_bloco: int = 65_536,
        atraso_retry_s: float = 0.4,
    ):
        self._cliente = cliente
        self._semaforo = semaforo
        self._tamanho_bloco = tamanho_bloco
        self._atraso_retry_s = atraso_retry_s
        self._tamanho: int | None = None
        self._blocos: dict[int, asyncio.Task[bytes]] = {}
        self.bytes_lidos: int = 0
        self.requisicoes: int = 0

    async def _size(self, path: str, **kwargs) -> int:
        if self._tamanho is not None:
            return self._tamanho
        async with self._semaforo:
            resp = await requisitar_com_retry(
                self._cliente, "HEAD", path, atraso_retry_s=self._atraso_retry_s
            )
            if resp.status_code == 404:
                raise FileNotFoundError(path)
            resp.raise_for_status()
            self._tamanho = int(resp.headers["content-length"])
            return self._tamanho

    async def _info(self, path: str, **kwargs) -> dict[str, object]:
        return {"size": await self._size(path), "type": "file"}

    async def _buscar_range_http(self, path: str, start: int, end: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end - 1}"}
        async with self._semaforo:
            resp = await requisitar_com_retry(
                self._cliente,
                "GET",
                path,
                headers=headers,
                atraso_retry_s=self._atraso_retry_s,
            )
            if resp.status_code == 404:
                raise FileNotFoundError(path)
            resp.raise_for_status()
            self.requisicoes += 1
            self.bytes_lidos += len(resp.content)
            return resp.content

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
        if (x // max(1, chunk_x)) - (fim // max(1, chunk_x)) <= gap_max_chunks:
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
    url_base_s3: str = URL_OPENMETEO_S3,
    atraso_retry_s: float = 0.5,
) -> list[str]:
    """Lista os prefixos de rodadas (`0000Z`, `0600Z`, `1200Z`, `1800Z`) disponíveis no S3."""
    prefixo = f"data_run/{modelo_id}/{dia.year:04d}/{dia.month:02d}/{dia.day:02d}/"
    url = f"{url_base_s3.rstrip('/')}/?list-type=2&prefix={prefixo}&delimiter=/"
    resp = await requisitar_com_retry(cliente, "GET", url, atraso_retry_s=atraso_retry_s)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return sorted(
        el.text.rstrip("/").split("/")[-1]
        for el in root.findall("s3:CommonPrefixes/s3:Prefix", _NS_S3)
        if el.text
    )


async def _ler_variavel_om(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    url_om: str,
    eh_grade_1d: bool,
    celulas_por_y: dict[int, tuple[list[int], list[int]]],
    n_celulas: int,
    n_passos: int,
    gap_max_chunks: int,
    atraso_retry_s: float,
) -> tuple[np.ndarray | None, int]:
    """Lê uma única variável `.om` para todas as células usando HTTP Range deduplicado."""
    fs_local = HttpxRangeFs(cliente, semaforo, atraso_retry_s=atraso_retry_s)
    try:
        reader = await OmFileReaderAsync.from_fsspec(fs_local, url_om)
    except FileNotFoundError:
        return None, 0

    try:
        shape = reader.shape
        chunks = reader.chunks
        n_t = min(n_passos, int(shape[-1]))
        chunk_x = int(chunks[1]) if len(chunks) >= 2 else 16
        saida = np.full((n_celulas, n_t), np.nan, dtype=np.float32)

        async def _buscar_faixa(
            y: int, x_ini: int, x_fim: int, xs_sub: list[int], pos_orig: list[int]
        ) -> None:
            fatia_y = slice(0, 1) if eh_grade_1d else slice(y, y + 1)
            bloco = await reader.read_array((fatia_y, slice(x_ini, x_fim + 1), slice(0, n_t)))
            rel = [x - x_ini for x in xs_sub]
            saida[pos_orig, :] = bloco[0, rel, :]

        tarefas = []
        for y, (xs_y, pos_y) in celulas_por_y.items():
            for x_ini, x_fim, idxs_locais in agrupar_faixas_por_chunk(
                xs_y, chunk_x, gap_max_chunks=gap_max_chunks
            ):
                xs_sub = [xs_y[i] for i in idxs_locais]
                pos_orig = [pos_y[i] for i in idxs_locais]
                tarefas.append(_buscar_faixa(y, x_ini, x_fim, xs_sub, pos_orig))

        await asyncio.gather(*tarefas)
        return saida, fs_local.bytes_lidos
    finally:
        reader.close()


def _gap_chunks_para_modelo(spec: DefinicaoModeloOpenMeteo) -> int:
    if spec.tipo_grade == "icon_icosaedrica":
        return 10
    if spec.tipo_grade == "ecmwf_o1280" or spec.modelo_id in (
        "ncep_gfs013",
        "ukmo_global_deterministic_10km",
    ):
        return 12
    return 20


async def coletar_dia_open_meteo(
    modelo_id: str,
    dia: date,
    horizonte_horas: int = HORIZONTE_ANALISE_HORAS,
    caminho_celulas: Path | None = None,
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
    concorrencia_ranges: int = 64,
    rodadas_filtro: tuple[str, ...] | None = None,
    url_base_s3: str = URL_OPENMETEO_S3,
    especificacao_override: DefinicaoModeloOpenMeteo | None = None,
    atraso_retry_s: float = 0.4,
    endereco_local: str | None = None,
) -> dict[str, object]:
    """Baixa todas as rodadas de `dia` de um modelo em `s3://openmeteo/data_run/` para Parquet."""
    spec = especificacao_override or MAPA_MODELOS_OPEN_METEO[modelo_id]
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

    gap_chunks = _gap_chunks_para_modelo(spec)
    limites = httpx.Limits(
        max_connections=concorrencia_ranges + 12,
        max_keepalive_connections=concorrencia_ranges,
    )
    bytes_rede_total = 0

    async with httpx.AsyncClient(
        timeout=45.0,
        limits=limites,
        transport=httpx.AsyncHTTPTransport(retries=3, local_address=endereco_local),
    ) as cliente:
        rodadas = await listar_rodadas_dia_s3(
            cliente, modelo_id, dia, url_base_s3=url_base_s3, atraso_retry_s=atraso_retry_s
        )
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

        async def _coletar_rodada(
            run: str,
        ) -> tuple[pl.DataFrame, float, list[str], int] | None:
            url_run = (
                f"{url_base_s3.rstrip('/')}/data_run/{modelo_id}/"
                f"{dia.year:04d}/{dia.month:02d}/{dia.day:02d}/{run}"
            )
            resp_meta = await requisitar_com_retry(
                cliente, "GET", f"{url_run}/meta.json", atraso_retry_s=atraso_retry_s
            )
            if resp_meta.status_code == 404:
                return None
            resp_meta.raise_for_status()
            meta = resp_meta.json()

            ref_dt = datetime.fromisoformat(meta["reference_time"])
            created_dt = datetime.fromisoformat(meta["created_at"])
            lat_h = round((created_dt - ref_dt).total_seconds() / 3600.0, 2)

            valid_dts_all = [
                datetime.fromisoformat(v if len(v) > 17 else v.replace("Z", ":00Z"))
                for v in meta.get("valid_times", [])
            ]
            n_passos_alvo = sum(
                1
                for dt_v in valid_dts_all
                if (dt_v - ref_dt).total_seconds() <= horizonte_horas * 3600.0
            )
            if n_passos_alvo == 0:
                return None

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
                        atraso_retry_s=atraso_retry_s,
                    )
                    for var in spec.variaveis
                )
            )

            matrizes: dict[str, np.ndarray] = {}
            bytes_run = 0
            for var, (mat, nbytes) in zip(spec.variaveis, resultados_vars, strict=True):
                bytes_run += nbytes
                if mat is not None:
                    matrizes[var] = mat

            if not matrizes:
                return None
            vars_enc = sorted(matrizes.keys())

            # Índice 0 de todo arquivo `.om` em `data_run/` ancora sempre em `valid_dts_all[0]`;
            # variáveis de intervalo (ex.: chuva/radiação com N-1 passos) recebem NaN no passo final
            # em vez de deslocar todos os timestamps em +1 passo (bug off-by-1 corrigido).
            n_t_real = min(n_passos_alvo, max(m.shape[1] for m in matrizes.values()))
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
                if mat.shape[1] < n_t_real:
                    cheia = np.full((n_cel, n_t_real), np.nan, dtype=np.float32)
                    cheia[:, : mat.shape[1]] = mat
                    vec = cheia.ravel()
                else:
                    vec = np.ascontiguousarray(mat[:, :n_t_real]).ravel()
                vec = sanitizar_variavel_open_meteo(var, vec)
                colunas[var] = pl.Series(vec, dtype=pl.Float32)

            return pl.DataFrame(colunas), lat_h, vars_enc, bytes_run

        resultados_rodadas = await asyncio.gather(*(_coletar_rodada(run) for run in rodadas))
        dfs_rodadas: list[pl.DataFrame] = []
        latencias_h: list[float] = []
        vars_encontradas_ultima: list[str] = []
        for item in resultados_rodadas:
            if item is not None:
                df_r, lat_h, vars_enc, bytes_run = item
                dfs_rodadas.append(df_r)
                latencias_h.append(lat_h)
                vars_encontradas_ultima = vars_enc
                bytes_rede_total += bytes_run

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
