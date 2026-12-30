# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor de produção direto de `s3://openmeteo/data/` (`$0,00`, zero cota HTTP 429).

Lê `data/{modelo}/static/meta.json` e só baixa os chunks `.om` quando `last_run_initialisation_time`
avançar em relação ao ponteiro persistido no R2 (`v2/meta/estado_coleta_estendida.json`).
Cobre:
- 14 modelos determinísticos globais ativos + variáveis convectivas (`CAPE`, `CIN`, `LI`, `weather_code`);
- `ncep_aigefs025_ensemble_mean` e `ncep_hgefs025_ensemble_mean` (média + spread completos);
- `precipitation_probability` oficial dos 8 ensembles globais ativos.
"""

from __future__ import annotations

import asyncio
import io
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from omfiles import OmFileReaderAsync

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.coletores.open_meteo_s3 import (
    HttpxRangeFs,
    sanitizar_variavel_open_meteo,
)
from aresta_pipelines.configuracao import (
    HORIZONTE_ANALISE_HORAS,
    MAPA_MODELOS_OPEN_METEO_CONVECTIVO,
    MODELOS_OPEN_METEO,
    URL_OPENMETEO_S3,
)
from aresta_pipelines.malha.grades_nativas import (
    GradeGaussianaO1280,
    GradeIcosaedricaIcon,
)
from aresta_pipelines.producao.pontos_producao import (
    CelulaProducao,
    PontoProducao,
    deduplicar_celulas_grade_regular,
)
from aresta_pipelines.producao.r2_sigv4 import InterfaceClienteR2


@dataclass(frozen=True)
class DefinicaoFonteDataS3:
    """Especificação de um modelo coletado continuamente em `s3://openmeteo/data/`."""

    modelo_id: str
    tipo_grade: str  # "regular_wgs84" | "ecmwf_o1280" | "icon_icosaedrica"
    variaveis: tuple[str, ...]
    passo_graus: float


def _construir_catalogo_data_s3() -> tuple[DefinicaoFonteDataS3, ...]:
    passos = {
        "ecmwf_ifs": 0.09,
        "ecmwf_ifs025": 0.25,
        "ecmwf_aifs025_single": 0.25,
        "ncep_gfs013": 0.125,
        "ncep_gfs025": 0.25,
        "ncep_aigfs025": 0.25,
        "ncep_hgefs025_ensemble_mean": 0.25,
        "ukmo_global_deterministic_10km": 0.09,
        "cmc_gem_gdps_15km": 0.15,
        "dwd_icon_global_native": 0.125,
        "dwd_aicon_global_native": 0.125,
        "meteofrance_arpege_world025": 0.25,
        "jma_gsm": 0.25,
        "cma_grapes_global": 0.15,
    }
    itens: list[DefinicaoFonteDataS3] = []
    for m in MODELOS_OPEN_METEO:
        if m.modelo_id == "dwd_icon":
            continue  # Encerrado em 2026-11-30; substituído por dwd_icon_global_native
        vars_unicas = list(m.variaveis)
        conv = MAPA_MODELOS_OPEN_METEO_CONVECTIVO.get(m.modelo_id)
        if conv is not None:
            for v in conv.variaveis:
                if v not in vars_unicas:
                    vars_unicas.append(v)
        itens.append(
            DefinicaoFonteDataS3(
                modelo_id=m.modelo_id,
                tipo_grade=m.tipo_grade,
                variaveis=tuple(vars_unicas),
                passo_graus=passos[m.modelo_id],
            )
        )

    # Média + spread completos do NOAA AIGEFS (IA ensemble 31 membros)
    itens.append(
        DefinicaoFonteDataS3(
            modelo_id="ncep_aigefs025_ensemble_mean",
            tipo_grade="regular_wgs84",
            variaveis=(
                "precipitation",
                "precipitation_spread",
                "temperature_2m",
                "temperature_2m_spread",
                "wind_u_component_10m",
                "wind_v_component_10m",
                "cloud_cover",
                "cloud_cover_low",
                "pressure_msl",
            ),
            passo_graus=0.25,
        )
    )

    # Probabilidade de chuva oficial dos 8 ensembles globais ativos em s3://openmeteo/data/
    ensembles_prob = (
        ("ecmwf_ifs025_ensemble", "regular_wgs84", 0.25),
        ("ecmwf_aifs025_ensemble", "regular_wgs84", 0.25),
        ("dwd_icon_global_eps_native", "icon_icosaedrica", 0.25),
        ("ncep_gefs025", "regular_wgs84", 0.25),
        ("ncep_aigefs025", "regular_wgs84", 0.25),
        ("cmc_gem_geps", "regular_wgs84", 0.5),
        ("ukmo_global_ensemble_20km", "regular_wgs84", 0.2),
        ("google_weathernext2_ensemble", "regular_wgs84", 0.25),
    )
    for eid, tgrade, passo in ensembles_prob:
        itens.append(
            DefinicaoFonteDataS3(
                modelo_id=eid,
                tipo_grade=tgrade,
                variaveis=("precipitation_probability",),
                passo_graus=passo,
            )
        )
    return tuple(itens)


FONTES_OPEN_METEO_DATA_S3: tuple[DefinicaoFonteDataS3, ...] = _construir_catalogo_data_s3()
MAPA_FONTES_OPEN_METEO_DATA_S3: dict[str, DefinicaoFonteDataS3] = {
    f.modelo_id: f for f in FONTES_OPEN_METEO_DATA_S3
}


def calcular_chunks_janela(
    init_ts: int,
    end_ts: int,
    dt_segundos: int,
    chunk_time_length: int,
    horizonte_horas: int = HORIZONTE_ANALISE_HORAS,
) -> list[tuple[int, int, int, int]]:
    """Retorna lista de `(chunk_idx, i_ini, i_fim_excl, t_base_chunk)` cobrindo `[init_ts, limite]`."""
    limite_ts = min(end_ts, init_ts + horizonte_horas * 3600 + dt_segundos)
    dur_chunk = dt_segundos * chunk_time_length
    c_ini = init_ts // dur_chunk
    c_fim = max(c_ini, (limite_ts - 1) // dur_chunk)
    blocos: list[tuple[int, int, int, int]] = []
    for c_idx in range(c_ini, c_fim + 1):
        t_base = c_idx * dur_chunk
        i0 = max(0, (init_ts - t_base) // dt_segundos)
        i1 = min(chunk_time_length, (limite_ts - t_base + dt_segundos - 1) // dt_segundos)
        if i1 > i0:
            blocos.append((c_idx, int(i0), int(i1), int(t_base)))
    return blocos


def _mapear_celulas_modelo_nao_regular(
    spec: DefinicaoFonteDataS3,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    dir_cache_grades: Path,
    url_base_s3: str,
) -> tuple[list[CelulaProducao], list[CelulaProducao]]:
    """Mapeia pontos públicos e de calibração em grades não regulares (O1280 / ICON icosaédrica)."""
    if spec.tipo_grade == "ecmwf_o1280":
        grade: GradeGaussianaO1280 | GradeIcosaedricaIcon = GradeGaussianaO1280()
    else:
        modelo_coord = (
            "dwd_icon_global_native"
            if spec.modelo_id == "dwd_aicon_global_native"
            else spec.modelo_id
        )
        arq_coord = dir_cache_grades / f"{modelo_coord}_coordinates.om"
        arq_coord.parent.mkdir(parents=True, exist_ok=True)
        if not arq_coord.exists() or arq_coord.stat().st_size == 0:
            url_c = f"{url_base_s3.rstrip('/')}/data/{modelo_coord}/static/coordinates.om"
            with httpx.Client(timeout=120.0, transport=httpx.HTTPTransport(retries=3)) as cli:
                resp = cli.get(url_c)
                resp.raise_for_status()
                arq_coord.write_bytes(resp.content)
        grade = GradeIcosaedricaIcon(caminho_coordinates_om=arq_coord, url_base_s3=url_base_s3)

    vistas_pub: dict[tuple[int, int], CelulaProducao] = {}
    for p in pontos_publicos:
        m = grade.mapear(p.latitude, p.longitude)
        vistas_pub[(m.idx_y, m.idx_x)] = CelulaProducao(
            celula_id=m.celula_id,
            escopo="publico",
            idx_y=m.idx_y,
            idx_x=m.idx_x,
            latitude=m.lat_celula,
            longitude=m.lon_celula,
        )

    vistas_cal: dict[tuple[int, int], CelulaProducao] = {}
    for p in pontos_calibracao:
        m = grade.mapear(p.latitude, p.longitude)
        if (m.idx_y, m.idx_x) in vistas_pub:
            continue
        vistas_cal[(m.idx_y, m.idx_x)] = CelulaProducao(
            celula_id=m.celula_id,
            escopo="calibracao",
            idx_y=m.idx_y,
            idx_x=m.idx_x,
            latitude=m.lat_celula,
            longitude=m.lon_celula,
        )

    return (
        sorted(vistas_pub.values(), key=lambda c: (c.idx_y, c.idx_x)),
        sorted(vistas_cal.values(), key=lambda c: (c.idx_y, c.idx_x)),
    )


async def _ler_variavel_chunks_om(
    cliente: httpx.AsyncClient,
    semaforo: asyncio.Semaphore,
    url_base_s3: str,
    modelo_id: str,
    variavel: str,
    blocos_chunk: list[tuple[int, int, int, int]],
    celulas: list[CelulaProducao],
    atraso_retry_s: float,
) -> tuple[np.ndarray, list[int]] | None:
    """Lê todos os chunks necessários de `variavel` apenas nas coordenadas de `celulas`."""
    por_y: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pos_c, cel in enumerate(celulas):
        por_y[cel.idx_y].append((pos_c, cel.idx_x))
    grupos_y = list(por_y.items())

    fatias_t: list[np.ndarray] = []
    tempos_s: list[tuple[int, int, int]] = []
    leu_algum_chunk = False

    for c_idx, i0, i1, t_base in blocos_chunk:
        n_t = i1 - i0
        mat = np.full((len(celulas), n_t), np.nan, dtype=np.float32)
        url_om = f"{url_base_s3.rstrip('/')}/data/{modelo_id}/{variavel}/chunk_{c_idx}.om"
        fs = HttpxRangeFs(cliente, semaforo, atraso_retry_s=atraso_retry_s)
        try:
            leitor = await OmFileReaderAsync.from_fsspec(fs, url_om)
        except FileNotFoundError:
            fatias_t.append(mat)
            tempos_s.append((t_base, i0, i1))
            continue

        leu_algum_chunk = True

        async def _ler_linha(iy: int, pares: list[tuple[int, int]], _leitor=leitor, _i0=i0, _i1=i1) -> tuple[list[int], np.ndarray]:
            xs = [x for _, x in pares]
            x_min, x_max = min(xs), max(xs)
            if x_max - x_min <= 256:
                bloco = await _leitor.read_array((iy, slice(x_min, x_max + 1), slice(_i0, _i1)))
                return [p for p, _ in pares], np.asarray(bloco[[x - x_min for x in xs], :], dtype=np.float32)
            # Para grades 1D (O1280/ICON), lê cada índice individualmente via Range deduplicado
            vals = await asyncio.gather(
                *(_leitor.read_array((iy, x, slice(_i0, _i1))) for x in xs)
            )
            return [p for p, _ in pares], np.asarray(vals, dtype=np.float32)

        res_linhas = await asyncio.gather(*(_ler_linha(iy, pares) for iy, pares in grupos_y))
        leitor.close()
        for posicoes, valores in res_linhas:
            for k, pos_c in enumerate(posicoes):
                mat[pos_c, :] = valores[k]
        fatias_t.append(mat)
        tempos_s.append((t_base, i0, i1))

    if not leu_algum_chunk:
        return None
    return np.concatenate(fatias_t, axis=1), tempos_s  # type: ignore[return-value]


def _serializar_parquet_memoria(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd", compression_level=5)
    return buf.getvalue()


async def coletar_modelo_open_meteo_data_s3(
    spec: DefinicaoFonteDataS3,
    ultimo_init_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    dir_cache_grades: Path,
    horizonte_horas: int = HORIZONTE_ANALISE_HORAS,
    url_base_s3: str = URL_OPENMETEO_S3,
    atraso_retry_s: float = 0.4,
) -> dict[str, object]:
    """Verifica `meta.json` em `s3://openmeteo/data/` e publica rodada nova no R2 (`publico` + `calibracao`)."""
    base = url_base_s3.rstrip("/")
    url_meta = f"{base}/data/{spec.modelo_id}/static/meta.json"
    semaforo = asyncio.Semaphore(24)

    async with httpx.AsyncClient(
        timeout=30.0,
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=24),
    ) as cli:
        r_meta = await requisitar_com_retry(cli, "GET", url_meta, atraso_retry_s=atraso_retry_s)
        if r_meta.status_code == 404:
            return {"modelo_id": spec.modelo_id, "status": "meta_ausente"}
        r_meta.raise_for_status()
        meta = r_meta.json()

        init_ts = int(meta["last_run_initialisation_time"])
        if init_ts <= ultimo_init_ts:
            return {"modelo_id": spec.modelo_id, "status": "sem_rodada_nova", "init_ts": init_ts}

        avail_ts = int(meta.get("last_run_availability_time", init_ts))
        end_ts = int(meta["data_end_time"])
        dt_s = int(meta["temporal_resolution_seconds"])
        ctl = int(meta["chunk_time_length"])
        blocos = calcular_chunks_janela(init_ts, end_ts, dt_s, ctl, horizonte_horas)

        # Descobre shape real da 1ª variável disponível para mapear grade regular sem suposições
        shape_amostra: tuple[int, ...] | None = None
        for var in spec.variaveis:
            url_probe = f"{base}/data/{spec.modelo_id}/{var}/chunk_{blocos[0][0]}.om"
            fs_p = HttpxRangeFs(cli, semaforo, atraso_retry_s=atraso_retry_s)
            try:
                lp = await OmFileReaderAsync.from_fsspec(fs_p, url_probe)
                shape_amostra = tuple(lp.shape)
                lp.close()
                break
            except FileNotFoundError:
                continue

        if shape_amostra is None:
            return {"modelo_id": spec.modelo_id, "status": "sem_chunks_disponiveis", "init_ts": init_ts}

        if spec.tipo_grade == "regular_wgs84":
            cels_pub, cels_cal = deduplicar_celulas_grade_regular(
                pontos_publicos,
                pontos_calibracao,
                spec.passo_graus,
                ny=shape_amostra[0],
                nx=shape_amostra[1],
            )
        else:
            cels_pub, cels_cal = _mapear_celulas_modelo_nao_regular(
                spec, pontos_publicos, pontos_calibracao, dir_cache_grades, base
            )

        todas_cels = [*cels_pub, *cels_cal]
        if not todas_cels:
            return {"modelo_id": spec.modelo_id, "status": "sem_pontos", "init_ts": init_ts}

        leituras = await asyncio.gather(
            *(
                _ler_variavel_chunks_om(
                    cli, semaforo, base, spec.modelo_id, var, blocos, todas_cels, atraso_retry_s
                )
                for var in spec.variaveis
            )
        )

    dados_vars: dict[str, np.ndarray] = {}
    info_tempos: list[tuple[int, int, int]] | None = None
    for var, res in zip(spec.variaveis, leituras, strict=True):
        if res is not None:
            dados_vars[var] = res[0]
            info_tempos = res[1]  # type: ignore[assignment]

    valid_s = np.array(
        [t_base + i * dt_s for t_base, i0, i1 in info_tempos for i in range(i0, i1)],  # type: ignore[union-attr]
        dtype=np.int64,
    )
    n_t = len(valid_s)
    lead_h = np.round((valid_s - init_ts) / 3600.0).astype(np.int16)
    ref_dt = datetime.fromtimestamp(init_ts, tz=UTC)
    carimbo = ref_dt.strftime("%Y%m%dT%H%M%SZ")
    particao = f"ano={ref_dt.year:04d}/mes={ref_dt.month:02d}/dia={ref_dt.day:02d}"

    chaves_pub: list[str] = []
    for escopo, inicio_c, cels_escopo in (
        ("publico", 0, cels_pub),
        ("calibracao", len(cels_pub), cels_cal),
    ):
        if not cels_escopo:
            continue
        n_c = len(cels_escopo)
        total = n_c * n_t
        cols: dict[str, object] = {
            "reference_time_utc": pl.Series(np.full(total, init_ts * 1_000_000, dtype=np.int64)).cast(
                pl.Datetime("us", "UTC")
            ),
            "created_at_utc": pl.Series(np.full(total, avail_ts * 1_000_000, dtype=np.int64)).cast(
                pl.Datetime("us", "UTC")
            ),
            "valid_time_utc": pl.Series(np.tile(valid_s * 1_000_000, n_c)).cast(
                pl.Datetime("us", "UTC")
            ),
            "lead_hours": pl.Series(np.tile(lead_h, n_c), dtype=pl.Int16),
            "celula_id": pl.Series(np.repeat([c.celula_id for c in cels_escopo], n_t), dtype=pl.String),
            "latitude": pl.Series(np.repeat([c.latitude for c in cels_escopo], n_t), dtype=pl.Float32),
            "longitude": pl.Series(np.repeat([c.longitude for c in cels_escopo], n_t), dtype=pl.Float32),
        }
        for var, mat in dados_vars.items():
            fatia = mat[inicio_c : inicio_c + n_c, :]
            vec = sanitizar_variavel_open_meteo(var, np.ascontiguousarray(fatia).ravel())
            cols[var] = pl.Series(vec, dtype=pl.Float32)

        bytes_pq = _serializar_parquet_memoria(pl.DataFrame(cols))
        prefixo = "v2/previsoes/estendido" if escopo == "publico" else "v2/calibracao/previsoes/estendido"
        chave = f"{prefixo}/{particao}/{spec.modelo_id}_{carimbo}.parquet"
        cliente_r2.publicar_objeto(chave, bytes_pq, content_type="application/vnd.apache.parquet")
        chaves_pub.append(chave)

    return {
        "modelo_id": spec.modelo_id,
        "status": "ok",
        "init_ts": init_ts,
        "variaveis": len(dados_vars),
        "chaves": chaves_pub,
    }
