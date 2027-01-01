# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor contínuo de produção do Google DeepMind WeatherNext 3 (`0,10°`) via GCS Zarr v3 (`$0,00`).

Substitui integralmente a coleta via BigQuery do `aresta_backend` lendo os shards
`sharding_indexed` (`[1, 48, 405, 360]`, Blosc/Zstd) de
`gs://weathernext_3_0_0_statistics/zarr/predictions.zarr/res_0p1` via HTTP Range coalescido:
- Aplica filtro proativo de países restritos (Seção 1(c) dos termos WeatherNext);
- Separa estritamente células `publico` (`v2/previsoes/weathernext_3/...`) e `calibracao`
  (`v2/calibracao/previsoes/weathernext_3/...`) sem duplicação;
- Coleta tanto as 4 rodadas principais de `168 h` (`00/06/12/18Z`) quanto as 20 horárias de `48 h`,
  mantendo conjunto deslizante de rodadas coletadas (`36 h`) para tolerar publicação fora de ordem
  (ex.: `07Z` horária publicar antes da `06Z` principal) sem saltar rodadas nem bloquear a fila.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import polars as pl
from google.auth.transport.requests import Request
from google.oauth2 import service_account

from aresta_pipelines.coletores.weathernext3_gcs import (
    CONVERSOES_WN3,
    INNER_X,
    INNER_Y,
    NX_INNER,
    SHARD_T,
    SHARD_X,
    SHARD_Y,
    _carregar_vetores_controle,
    _ler_shard_variavel,
    horizonte_alvo_rodada,
    indice_init_para_utc,
    obter_publicado_em_utc,
)
from aresta_pipelines.configuracao import (
    HORIZONTE_ANALISE_HORAS,
    HORIZONTE_INTERMEDIARIO_WN3_HORAS,
    URL_WEATHERNEXT_SPATIAL_META,
    URL_WEATHERNEXT_STATS_BASE,
    VARIAVEIS_WEATHERNEXT_3,
)
from aresta_pipelines.malha.grades_nativas import GradeWeatherNext0p1
from aresta_pipelines.producao.pontos_producao import CelulaProducao, PontoProducao
from aresta_pipelines.producao.r2_sigv4 import InterfaceClienteR2

_ESCOPO_GCS_LEITURA = ("https://www.googleapis.com/auth/devstorage.read_only",)

# Caixas geográficas conservadoras de países restritos (Anexo Técnico da PMA-0035 §4)
_CAIXAS_PAISES_RESTRITOS: tuple[tuple[float, float, float, float], ...] = (
    (20.0, 46.0, 122.0, 154.5),  # Japão (JP)
    (33.0, 43.2, 124.0, 131.5),  # Coreia do Sul e Norte (KR/KP)
    (-11.5, 6.5, 94.5, 141.5),  # Indonésia (ID)
    (19.5, 23.6, -85.2, -73.9),  # Cuba (CU)
    (24.8, 40.0, 43.8, 63.6),  # Irã (IR)
    (44.2, 50.1, 32.3, 40.3),  # Crimeia, Donetsk e Luhansk
)


def eh_ponto_em_pais_restrito(lat: float, lon: float) -> bool:
    """Verifica se a coordenada cai em alguma caixa conservadora de país restrito do WeatherNext."""
    return any(
        lat_min <= lat <= lat_max and lon_min <= lon <= lon_max
        for lat_min, lat_max, lon_min, lon_max in _CAIXAS_PAISES_RESTRITOS
    )


def deduplicar_celulas_weathernext_0p1(
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
) -> tuple[list[CelulaProducao], list[CelulaProducao]]:
    """Filtra países restritos e deduplica pontos na grade `0,10°` nativa separando público e calibração."""
    grade = GradeWeatherNext0p1()
    vistas_pub: dict[tuple[int, int], CelulaProducao] = {}
    for p in pontos_publicos:
        if eh_ponto_em_pais_restrito(p.latitude, p.longitude):
            continue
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
        if eh_ponto_em_pais_restrito(p.latitude, p.longitude):
            continue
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


def criar_provedor_token_service_account(credenciais_json: str) -> Callable[[], str]:
    """Cria um provedor de `access_token` OAuth2 (`devstorage.read_only`) a partir de uma SA JSON."""
    bruto = credenciais_json.strip()
    if not bruto:
        raise ValueError("Variável GCP_WEATHERNEXT_SA_JSON vazia ou ausente.")
    try:
        info = json.loads(bruto)
    except json.JSONDecodeError as exc:
        raise ValueError("GCP_WEATHERNEXT_SA_JSON contém JSON inválido.") from exc

    creds = service_account.Credentials.from_service_account_info(
        info, scopes=list(_ESCOPO_GCS_LEITURA)
    )

    def _obter() -> str:
        if not creds.valid:
            creds.refresh(Request())
        if not creds.token:
            raise RuntimeError("Falha ao obter token OAuth2 para leitura do WeatherNext 3 no GCS.")
        return str(creds.token)

    return _obter


def _serializar_parquet_zstd(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd", compression_level=5)
    return buf.getvalue()


async def coletar_weathernext3_producao(
    rodadas_coletadas_ts: list[int],
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    provedor_token: Callable[[], str],
    horizonte_principal_h: int = HORIZONTE_ANALISE_HORAS,
    horizonte_intermediario_h: int = HORIZONTE_INTERMEDIARIO_WN3_HORAS,
    variaveis: tuple[str, ...] = VARIAVEIS_WEATHERNEXT_3,
    url_stats_base: str = URL_WEATHERNEXT_STATS_BASE,
    url_spatial_meta: str = URL_WEATHERNEXT_SPATIAL_META,
    janela_horas: int = 24,
    retencao_ponteiro_horas: int = 36,
    max_rodadas_por_tick: int = 4,
    concorrencia_http: int = 24,
    agora: datetime | None = None,
    atraso_retry_s: float = 0.4,
) -> dict[str, object]:
    """Coleta rodadas novas do WeatherNext 3 (`res_0p1`) no GCS Zarr v3 e publica Parquets no R2 v2."""
    ref_agora = agora or datetime.now(tz=UTC)
    corte_retencao = int((ref_agora - timedelta(hours=retencao_ponteiro_horas)).timestamp())
    coletados = {int(ts) for ts in rodadas_coletadas_ts if int(ts) >= corte_retencao}

    cels_pub, cels_cal = deduplicar_celulas_weathernext_0p1(pontos_publicos, pontos_calibracao)
    todas = [*cels_pub, *cels_cal]
    if not todas:
        return {
            "fonte_id": "weathernext_3",
            "status": "sem_pontos",
            "rodadas_publicadas": [],
            "chaves": [],
            "ultimo_init_ts": max(coletados, default=0),
            "rodadas_coletadas_ts": sorted(coletados),
        }

    estrutura_shards: dict[tuple[int, int], dict[int, list[tuple[int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pos, cel in enumerate(todas):
        sy, sx = cel.idx_y // SHARD_Y, cel.idx_x // SHARD_X
        iy, ix = (cel.idx_y % SHARD_Y) // INNER_Y, (cel.idx_x % SHARD_X) // INNER_X
        ic_idx = iy * NX_INNER + ix
        estrutura_shards[(sy, sx)][ic_idx].append((cel.idx_y % INNER_Y, cel.idx_x % INNER_X, pos))

    shards_prontos = {
        chave_shard: {
            ic_idx: (
                np.array([t[0] for t in lista], dtype=np.int32),
                np.array([t[1] for t in lista], dtype=np.int32),
                np.array([t[2] for t in lista], dtype=np.int32),
            )
            for ic_idx, lista in mapa_ic.items()
        }
        for chave_shard, mapa_ic in estrutura_shards.items()
    }

    vars_ativas = [
        (var_zarr, col_nome, conv)
        for var_zarr, col_nome, conv in CONVERSOES_WN3
        if var_zarr in variaveis
    ]
    n_cel = len(todas)
    headers_auth = {"Authorization": f"Bearer {provedor_token()}"}
    semaforo = asyncio.Semaphore(concorrencia_http)
    limites = httpx.Limits(
        max_connections=concorrencia_http + 8,
        max_keepalive_connections=concorrencia_http,
    )

    chaves_pub: list[str] = []
    rodadas_publicadas: list[str] = []

    async with httpx.AsyncClient(timeout=45.0, limits=limites) as cliente:
        proc_arr, ml_arr = await _carregar_vetores_controle(
            cliente, semaforo, headers_auth, url_stats_base, atraso_retry_s
        )

        hora_teto = ref_agora.replace(minute=0, second=0, microsecond=0)
        hora_piso = hora_teto - timedelta(hours=janela_horas)
        candidatas: list[tuple[datetime, int, int, int]] = []
        cur = hora_piso
        while cur <= hora_teto:
            init_ts = int(cur.timestamp())
            idx_init = indice_init_para_utc(cur)
            h_alvo = horizonte_alvo_rodada(
                cur.hour, horizonte_principal_h, horizonte_intermediario_h
            )
            if (
                init_ts not in coletados
                and 0 <= idx_init < len(proc_arr)
                and bool(proc_arr[idx_init])
                and int(ml_arr[idx_init]) >= h_alvo
            ):
                candidatas.append((cur, init_ts, idx_init, h_alvo))
            cur += timedelta(hours=1)

        candidatas = candidatas[:max_rodadas_por_tick]
        if not candidatas:
            return {
                "fonte_id": "weathernext_3",
                "status": "sem_rodada_nova",
                "rodadas_publicadas": [],
                "chaves": [],
                "ultimo_init_ts": max(coletados, default=0),
                "rodadas_coletadas_ts": sorted(coletados),
            }

        pubs = await asyncio.gather(
            *(
                obter_publicado_em_utc(
                    cliente, semaforo, headers_auth, init_dt, url_spatial_meta, atraso_retry_s
                )
                for init_dt, _, _, _ in candidatas
            )
        )

        for (init_dt, init_ts, idx_init, h_ef), pub_dt in zip(candidatas, pubs, strict=True):
            n_t_blocos = math.ceil(h_ef / SHARD_T)
            matrizes = {
                col_nome: np.full((n_cel, h_ef), np.nan, dtype=np.float32)
                for _, col_nome, _ in vars_ativas
            }
            tarefas = [
                _ler_shard_variavel(
                    cliente=cliente,
                    semaforo=semaforo,
                    headers_auth=headers_auth,
                    url_stats_base=url_stats_base,
                    var_zarr=var_zarr,
                    idx_init=idx_init,
                    t_bloco=t_bloco,
                    sy=sy,
                    sx=sx,
                    mapa_inner=mapa_ic,
                    destino=matrizes[col_nome],
                    h_ef=h_ef,
                    tipo_conv=conv,
                    atraso_retry_s=atraso_retry_s,
                )
                for var_zarr, col_nome, conv in vars_ativas
                for t_bloco in range(n_t_blocos)
                for (sy, sx), mapa_ic in shards_prontos.items()
            ]
            await asyncio.gather(*tarefas)

            u_mat = matrizes.get("vento_u_ms")
            v_mat = matrizes.get("vento_v_ms")
            if u_mat is not None and v_mat is not None:
                matrizes["vento_dir_graus"] = (
                    (np.degrees(np.arctan2(-u_mat, -v_mat)) + 360.0) % 360.0
                ).astype(np.float32)

            carimbo = init_dt.strftime("%Y%m%dT%H%M%SZ")
            particao = f"ano={init_dt.year:04d}/mes={init_dt.month:02d}/dia={init_dt.day:02d}"
            init_us = init_ts * 1_000_000
            lead_base = np.arange(1, h_ef + 1, dtype=np.int16)

            for escopo, ini_c, cels_esc in (
                ("publico", 0, cels_pub),
                ("calibracao", len(cels_pub), cels_cal),
            ):
                if not cels_esc:
                    continue
                n_c = len(cels_esc)
                total = n_c * h_ef
                lead_arr = np.tile(lead_base, n_c)
                valid_us = init_us + lead_arr.astype(np.int64) * 3_600_000_000
                colunas: dict[str, object] = {
                    "reference_time_utc": pl.Series(
                        np.full(total, init_us, dtype=np.int64)
                    ).cast(pl.Datetime("us", "UTC")),
                    "created_at_utc": pl.Series(
                        [pub_dt] * total, dtype=pl.Datetime("us", "UTC")
                    ),
                    "valid_time_utc": pl.Series(valid_us).cast(pl.Datetime("us", "UTC")),
                    "lead_hours": pl.Series(lead_arr, dtype=pl.Int16),
                    "celula_id": pl.Series(
                        np.repeat([c.celula_id for c in cels_esc], h_ef), dtype=pl.String
                    ),
                    "latitude": pl.Series(
                        np.repeat([c.latitude for c in cels_esc], h_ef), dtype=pl.Float32
                    ),
                    "longitude": pl.Series(
                        np.repeat([c.longitude for c in cels_esc], h_ef), dtype=pl.Float32
                    ),
                }
                for col_nome, mat in matrizes.items():
                    fatia = mat[ini_c : ini_c + n_c, :]
                    colunas[col_nome] = pl.Series(
                        np.ascontiguousarray(fatia).ravel(), dtype=pl.Float32
                    )

                prefixo = (
                    "v2/previsoes/weathernext_3"
                    if escopo == "publico"
                    else "v2/calibracao/previsoes/weathernext_3"
                )
                chave = f"{prefixo}/{particao}/weathernext_3_{carimbo}.parquet"
                cliente_r2.publicar_objeto(
                    chave,
                    _serializar_parquet_zstd(pl.DataFrame(colunas)),
                    content_type="application/vnd.apache.parquet",
                )
                chaves_pub.append(chave)

            coletados.add(init_ts)
            rodadas_publicadas.append(init_dt.strftime("%Y-%m-%dT%H:%M:%SZ"))

    return {
        "fonte_id": "weathernext_3",
        "status": "ok",
        "rodadas_publicadas": rodadas_publicadas,
        "chaves": chaves_pub,
        "ultimo_init_ts": max(coletados),
        "rodadas_coletadas_ts": sorted(coletados),
    }
