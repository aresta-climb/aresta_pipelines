# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Orquestrador contínuo de produção (30 min + sincronização diária CHIRPS) para o Data Lake v2.

Coleta e grava diretamente em Parquet (`zstd`) sob `v2/...` no Cloudflare R2 privado
(`aresta-clima-historico`), integrando-se automaticamente ao backup diário D-2 no Google Drive
(`arquivar-datalake-google-drive.yml` do `aresta_backend`):
- `s3://openmeteo/data/` (`$0,00`, zero 429): 14 determinísticos + convectivos + 8 probabilidades
  de ensemble + `AIGEFS`/`HGEFS` média e spread;
- `ensemble-api` (via proxy `vm-servicos` em micro-lotes espaçados): apenas os 2 ensembles sem
  membros individuais em Open Data (`dwd_icon_global_eps` 40 m. e `cmc_gem_geps` 21 m.);
- Ensembles diretos Open Data (`$0,00`, zero 429): NOAA AIGEFS (31 m.), NOAA GEFS CAPE (31 m.),
  ECMWF IFS-ENS MUCAPE (51 m. no GCS) e Met Office MOGREPS-G (18 m. NetCDF4);
- Dynamical.org Icechunk (`$0,00`, zero 429): `ecmwf_ifs_ens` (51 m.), `ecmwf_aifs_ens` (51 m. IA),
  `noaa_gefs` (31 m.) + `NASA GPM IMERG Late` (30 min);
- Observações de alta resolução: `NOAA GOES-19 GLM` (raios reais) e `CPTEC/INPE MERGE` (chuva 1 h);
- `UCSB CHIRPS Preliminary` (`--somente-chirps` diário às 08:00 UTC): grava no R2 se dia aberto ou
  realiza append POSIX `ustar` no `observacoes_AAAA-MM-DD.tar` no Google Drive atualizando o índice.
"""

from __future__ import annotations

import asyncio
import io
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import zarr

from aresta_pipelines.coletores.dynamical_zarr import (
    _array_tempo_para_segundos,
    _calcular_probabilidade_limiar,
    _converter_precipitacao_para_mm,
    _ler_bloco_previsao_normalizado,
    _mapear_eixo_mais_proximo,
    _resumir_membros_sem_warning,
    abrir_grupo_icechunk_http,
)
from aresta_pipelines.coletores.goes19_glm import (
    extrair_flashes_brasil_netcdf,
    listar_chaves_glm_hora,
)
from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.coletores.inpe_merge import extrair_chuva_brasil_grib2
from aresta_pipelines.configuracao import (
    BBOX_BRASIL_PARDIG,
    HORIZONTE_ANALISE_HORAS,
    MAPA_FONTES_DYNAMICAL,
    URL_GOES19_S3,
    URL_INDICE_PICOS,
    URL_INPE_MERGE_HOURLY,
    URL_OPENMETEO_S3,
    URL_WEATHERNEXT_SPATIAL_META,
    URL_WEATHERNEXT_STATS_BASE,
    VARIAVEIS_WEATHERNEXT_3,
)
from aresta_pipelines.producao.coletor_ensemble_api import (
    MODELOS_ENSEMBLE_API,
    URL_ENSEMBLE_API_PADRAO,
    DefinicaoEnsembleApi,
    coletar_modelo_ensemble_api,
)
from aresta_pipelines.producao.coletor_ensembles_open_data import (
    FONTES_ENSEMBLES_OPEN_DATA,
    URL_AIGEFS_S3_PADRAO,
    URL_ECMWF_GCS_PADRAO,
    URL_GEFS_S3_PADRAO,
    URL_UKMO_MOGREPS_S3_PADRAO,
    coletar_fonte_ensemble_open_data,
)
from aresta_pipelines.producao.coletor_open_meteo_data_s3 import (
    FONTES_OPEN_METEO_DATA_S3,
    DefinicaoFonteDataS3,
    coletar_modelo_open_meteo_data_s3,
)
from aresta_pipelines.producao.coletor_weathernext3_producao import (
    coletar_weathernext3_producao,
    criar_provedor_token_service_account,
)
from aresta_pipelines.producao.drive_tar_append import (
    InterfaceClienteDrive,
    publicar_observacao_tardia_com_append_tar,
)
from aresta_pipelines.producao.pontos_producao import (
    PontoProducao,
    carregar_picos_publicos_http,
    carregar_pontos_calibracao_supabase,
    deduplicar_celulas_grade_regular,
)
from aresta_pipelines.producao.r2_sigv4 import (
    CHAVE_ESTADO_COLETA_ESTENDIDA,
    InterfaceClienteR2,
    ler_json_r2,
    relatar_erro_sentry,
    salvar_json_r2,
)

SERVICO_SENTRY_PRODUCAO = "aresta-pipelines-datalake-30m"
FONTES_ENSEMBLE_DYNAMICAL: tuple[str, ...] = ("ecmwf_ifs_ens", "ecmwf_aifs_ens", "noaa_gefs")


@dataclass(frozen=True)
class ConfiguracaoExecucaoProducao:
    """Parâmetros operacionais e endpoints do ciclo de produção do Data Lake estendido."""

    cliente_r2: InterfaceClienteR2
    cliente_drive: InterfaceClienteDrive | None = None
    pasta_raiz_drive_id: str | None = None
    url_indice_picos: str = URL_INDICE_PICOS
    supabase_url: str | None = None
    supabase_secret_key: str | None = None
    url_openmeteo_s3: str = URL_OPENMETEO_S3
    url_ensemble_api: str = URL_ENSEMBLE_API_PADRAO
    token_ensemble_proxy: str | None = None
    cf_access_client_id_ensemble_proxy: str | None = None
    cf_access_client_secret_ensemble_proxy: str | None = None
    url_goes19_s3: str = URL_GOES19_S3
    url_inpe_merge: str = URL_INPE_MERGE_HOURLY
    url_aigefs_s3: str = URL_AIGEFS_S3_PADRAO
    url_gefs_s3: str = URL_GEFS_S3_PADRAO
    url_ecmwf_gcs: str = URL_ECMWF_GCS_PADRAO
    url_ukmo_mogreps_s3: str = URL_UKMO_MOGREPS_S3_PADRAO
    url_weathernext3_gcs: str = URL_WEATHERNEXT_STATS_BASE
    url_weathernext3_spatial_meta: str = URL_WEATHERNEXT_SPATIAL_META
    gcp_weathernext_sa_json: str | None = None
    provedor_token_weathernext3: Callable[[], str] | None = None
    variaveis_weathernext3: tuple[str, ...] = VARIAVEIS_WEATHERNEXT_3
    dsn_sentry: str | None = None
    fontes_open_meteo_s3: tuple[DefinicaoFonteDataS3, ...] = FONTES_OPEN_METEO_DATA_S3
    fontes_ensemble_api: tuple[DefinicaoEnsembleApi, ...] = MODELOS_ENSEMBLE_API
    fontes_ensembles_open_data: tuple[str, ...] = FONTES_ENSEMBLES_OPEN_DATA
    fontes_dynamical_ensembles: tuple[str, ...] = FONTES_ENSEMBLE_DYNAMICAL
    incluir_open_meteo_s3: bool = True
    incluir_ensemble_api: bool = True
    incluir_ensembles_open_data: bool = True
    incluir_weathernext3: bool = True
    incluir_dynamical_ensembles: bool = True
    incluir_goes19_glm: bool = True
    incluir_inpe_merge: bool = True
    incluir_imerg_late: bool = True
    incluir_chirps_prelim: bool = False
    pausa_ensemble_api_s: float | None = None
    atraso_retry_s: float = 0.4
    atraso_429_s: float = 62.0
    agora: datetime | None = None
    abridor_zarr: Callable[[str], zarr.Group] = abrir_grupo_icechunk_http


def _df_para_parquet_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd", compression_level=5)
    return buf.getvalue()


def _coletar_dynamical_ensemble_incremental(
    fonte_id: str,
    ponteiro_ts: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    abridor_zarr: Callable[[str], zarr.Group],
    agora: datetime,
    max_rodadas: int = 2,
) -> tuple[int, list[str]]:
    """Extrai rodadas novas (`init_time > ponteiro_ts`) de um ensemble da Dynamical.org para o R2."""
    spec = MAPA_FONTES_DYNAMICAL[fonte_id]
    grp = abridor_zarr(spec.url_icechunk)
    init_s = _array_tempo_para_segundos(grp["init_time"])
    novos = [int(i) for i in np.nonzero(init_s > ponteiro_ts)[0]]
    if not novos:
        return ponteiro_ts, []
    novos = novos[-max_rodadas:]

    lead_s = _array_tempo_para_segundos(grp["lead_time"])
    n_leads = int(len(np.nonzero(lead_s <= HORIZONTE_ANALISE_HORAS * 3600)[0]))
    lead_sub = lead_s[:n_leads]
    lead_h = np.round(lead_sub / 3600.0).astype(np.int16)
    dt_s = np.zeros(n_leads, dtype=np.int64)
    if n_leads > 1:
        dt_s[1:] = np.diff(lead_sub)

    lats_g = np.asarray(grp["latitude"][:], dtype=np.float64)
    lons_g = np.asarray(grp["longitude"][:], dtype=np.float64)
    cels_pub, cels_cal = deduplicar_celulas_grade_regular(
        pontos_publicos, pontos_calibracao, 0.25, ny=721, nx=1440, lat_norte_para_sul=lats_g[0] > lats_g[-1]
    )
    todas = [*cels_pub, *cels_cal]
    if not todas:
        return ponteiro_ts, []

    ys = _mapear_eixo_mais_proximo(lats_g, np.array([c.latitude for c in todas]))
    xs = _mapear_eixo_mais_proximo(lons_g, np.array([c.longitude for c in todas]))
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ry, rx = ys - y0, xs - x0
    vars_disp = [v for v in spec.variaveis if v in grp]
    avail_us = int(agora.timestamp()) * 1_000_000

    chaves_pub: list[str] = []
    maior_ts = ponteiro_ts

    for idx_init in novos:
        ref_s = int(init_s[idx_init])
        ref_dt = datetime.fromtimestamp(ref_s, tz=UTC)
        carimbo = ref_dt.strftime("%Y%m%dT%H%M%SZ")
        particao = f"ano={ref_dt.year:04d}/mes={ref_dt.month:02d}/dia={ref_dt.day:02d}"

        extraidos: dict[str, np.ndarray] = {}
        for var in vars_disp:
            bloco = _ler_bloco_previsao_normalizado(grp[var], idx_init, n_leads, y0, y1, x0, x1, True)
            extraidos[var] = bloco[:, :, ry, rx]

        for escopo, ini_c, cels_esc in (("publico", 0, cels_pub), ("calibracao", len(cels_pub), cels_cal)):
            if not cels_esc:
                continue
            n_c = len(cels_esc)
            fim_c = ini_c + n_c
            total = n_c * n_leads
            cols: dict[str, object] = {
                "reference_time_utc": pl.Series(np.full(total, ref_s * 1_000_000, dtype=np.int64)).cast(
                    pl.Datetime("us", "UTC")
                ),
                "created_at_utc": pl.Series(np.full(total, avail_us, dtype=np.int64)).cast(
                    pl.Datetime("us", "UTC")
                ),
                "valid_time_utc": pl.Series(np.tile((ref_s + lead_sub) * 1_000_000, n_c)).cast(
                    pl.Datetime("us", "UTC")
                ),
                "lead_hours": pl.Series(np.tile(lead_h, n_c), dtype=pl.Int16),
                "celula_id": pl.Series(np.repeat([c.celula_id for c in cels_esc], n_leads), dtype=pl.String),
                "latitude": pl.Series(np.repeat([c.latitude for c in cels_esc], n_leads), dtype=pl.Float32),
                "longitude": pl.Series(np.repeat([c.longitude for c in cels_esc], n_leads), dtype=pl.Float32),
            }

            def _ach(m_tc: np.ndarray) -> pl.Series:
                return pl.Series(np.ascontiguousarray(m_tc.T).ravel(), dtype=pl.Float32)

            if "precipitation_surface" in extraidos:
                mm = _converter_precipitacao_para_mm(extraidos["precipitation_surface"][:, :, ini_c:fim_c], dt_s)
                med, spr, qs = _resumir_membros_sem_warning(mm, (10.0, 25.0, 50.0, 75.0, 90.0))
                cols["chuva_mm"] = _ach(med)
                cols["chuva_spread_mm"] = _ach(spr)
                cols["chuva_p10_mm"] = _ach(qs[10.0])
                cols["chuva_p25_mm"] = _ach(qs[25.0])
                cols["chuva_p50_mm"] = _ach(qs[50.0])
                cols["chuva_p75_mm"] = _ach(qs[75.0])
                cols["chuva_p90_mm"] = _ach(qs[90.0])
                cols["prob_chuva_0p2mm"] = _ach(_calcular_probabilidade_limiar(mm, 0.2))
                cols["prob_chuva_2mm"] = _ach(_calcular_probabilidade_limiar(mm, 2.0))
                cols["prob_chuva_10mm"] = _ach(_calcular_probabilidade_limiar(mm, 10.0))
                arred = np.round(mm, 1)  # (T, M, C)
                cols["chuva_membros_mm"] = pl.Series(
                    [arred[t, :, c].tolist() for c in range(n_c) for t in range(n_leads)],
                    dtype=pl.List(pl.Float32),
                )
            if "temperature_2m" in extraidos:
                med, spr, qs = _resumir_membros_sem_warning(
                    extraidos["temperature_2m"][:, :, ini_c:fim_c], (10.0, 50.0, 90.0)
                )
                cols["temp_c"] = _ach(med)
                cols["temp_spread_c"] = _ach(spr)
                cols["temp_p10_c"] = _ach(qs[10.0])
                cols["temp_p50_c"] = _ach(qs[50.0])
                cols["temp_p90_c"] = _ach(qs[90.0])
            if "dew_point_temperature_2m" in extraidos:
                med, spr, _ = _resumir_membros_sem_warning(
                    extraidos["dew_point_temperature_2m"][:, :, ini_c:fim_c]
                )
                cols["ponto_orvalho_c"] = _ach(med)
                cols["ponto_orvalho_spread_c"] = _ach(spr)
            if "relative_humidity_2m" in extraidos:
                med, spr, _ = _resumir_membros_sem_warning(
                    extraidos["relative_humidity_2m"][:, :, ini_c:fim_c]
                )
                cols["umidade_relativa_pct"] = _ach(med)
                cols["umidade_relativa_spread_pct"] = _ach(spr)
            if "wind_u_10m" in extraidos and "wind_v_10m" in extraidos:
                u_m = extraidos["wind_u_10m"][:, :, ini_c:fim_c]
                v_m = extraidos["wind_v_10m"][:, :, ini_c:fim_c]
                vel_kmh = np.hypot(u_m, v_m) * np.float32(3.6)
                vel_med, _, vel_q = _resumir_membros_sem_warning(vel_kmh, (90.0,))
                u_med, _, _ = _resumir_membros_sem_warning(u_m)
                v_med, _, _ = _resumir_membros_sem_warning(v_m)
                dir_g = (np.degrees(np.arctan2(-u_med, -v_med)) + 360.0) % 360.0
                cols["vento_u_ms"] = _ach(u_med)
                cols["vento_v_ms"] = _ach(v_med)
                cols["vento_kmh"] = _ach(vel_med)
                cols["vento_p90_kmh"] = _ach(vel_q[90.0])
                cols["vento_dir_graus"] = _ach(dir_g.astype(np.float32))
            for var_raj in ("wind_gust_10m", "wind_gust_surface"):
                if var_raj in extraidos:
                    raj_kmh = extraidos[var_raj][:, :, ini_c:fim_c] * np.float32(3.6)
                    med, _, qs = _resumir_membros_sem_warning(raj_kmh, (90.0,))
                    cols["rajada_kmh"] = _ach(med)
                    cols["rajada_p90_kmh"] = _ach(qs[90.0])
            if "total_cloud_cover_atmosphere" in extraidos:
                med, _, _ = _resumir_membros_sem_warning(
                    extraidos["total_cloud_cover_atmosphere"][:, :, ini_c:fim_c]
                )
                cols["cobertura_nuvens_pct"] = _ach(med)
            if "downward_short_wave_radiation_flux_surface" in extraidos:
                med, _, _ = _resumir_membros_sem_warning(
                    extraidos["downward_short_wave_radiation_flux_surface"][:, :, ini_c:fim_c]
                )
                cols["radiacao_solar_wm2"] = _ach(med)
            if "pressure_reduced_to_mean_sea_level" in extraidos:
                med, _, _ = _resumir_membros_sem_warning(
                    extraidos["pressure_reduced_to_mean_sea_level"][:, :, ini_c:fim_c] / np.float32(100.0)
                )
                cols["pressao_nivel_mar_hpa"] = _ach(med)

            prefixo = "v2/previsoes/dynamical" if escopo == "publico" else "v2/calibracao/previsoes/dynamical"
            chave = f"{prefixo}/{particao}/{fonte_id}_{carimbo}.parquet"
            cliente_r2.publicar_objeto(chave, _df_para_parquet_bytes(pl.DataFrame(cols)), "application/vnd.apache.parquet")
            chaves_pub.append(chave)
        maior_ts = max(maior_ts, ref_s)

    return maior_ts, chaves_pub


async def _coletar_goes19_glm_incremental(
    ultima_chave: str,
    agora: datetime,
    cliente_r2: InterfaceClienteR2,
    url_base_s3: str,
    atraso_retry_s: float,
) -> tuple[str, list[str]]:
    """Coleta arquivos `.nc` novos das últimas 2 horas do NOAA GOES-19 GLM e grava Parquet no R2."""
    horas_alvo = sorted(
        {
            (agora - timedelta(hours=h)).replace(minute=0, second=0, microsecond=0)
            for h in (2, 1, 0)
        }
    )
    semaforo = asyncio.Semaphore(24)
    base = url_base_s3.rstrip("/")

    async with httpx.AsyncClient(timeout=30.0) as cli:
        listas = await asyncio.gather(
            *(
                listar_chaves_glm_hora(cli, dt.date(), dt.hour, url_base_s3=base, atraso_retry_s=atraso_retry_s)
                for dt in horas_alvo
            )
        )
        chaves_novas = sorted(k for sub in listas for k in sub if k > ultima_chave)
        if not chaves_novas:
            return ultima_chave, []

        async def _baixar(chave: str):
            async with semaforo:
                r = await requisitar_com_retry(cli, "GET", f"{base}/{chave}", atraso_retry_s=atraso_retry_s)
                r.raise_for_status()
                return extrair_flashes_brasil_netcdf(r.content)

        blocos = [b for b in await asyncio.gather(*(_baixar(k) for k in chaves_novas)) if b is not None]

    nova_ultima = chaves_novas[-1]
    if not blocos:
        return nova_ultima, []

    df = pl.DataFrame(
        {
            "timestamp_utc": pl.Series(np.concatenate([b[0] for b in blocos])).cast(pl.Datetime("us", "UTC")),
            "latitude": pl.Series(np.concatenate([b[1] for b in blocos]), dtype=pl.Float32),
            "longitude": pl.Series(np.concatenate([b[2] for b in blocos]), dtype=pl.Float32),
            "energia_fj": pl.Series(np.concatenate([b[3] for b in blocos]), dtype=pl.Float32),
            "area_km2": pl.Series(np.concatenate([b[4] for b in blocos]), dtype=pl.Float32),
        }
    ).sort("timestamp_utc")

    carimbo = agora.strftime("%Y%m%dT%H%M%SZ")
    chaves_pub: list[str] = []
    for (dia_val,), sub_df in df.with_columns(pl.col("timestamp_utc").dt.date().alias("_d")).group_by(["_d"]):
        d_utc: date = dia_val  # type: ignore[assignment]
        part = f"ano={d_utc.year:04d}/mes={d_utc.month:02d}/dia={d_utc.day:02d}"
        chave = f"v2/observacoes/goes19_glm/{part}/glm_{carimbo}.parquet"
        cliente_r2.publicar_objeto(
            chave,
            _df_para_parquet_bytes(sub_df.drop("_d")),
            "application/vnd.apache.parquet",
        )
        chaves_pub.append(chave)
    return nova_ultima, chaves_pub


async def _coletar_inpe_merge_incremental(
    ultimo_ts: int,
    horas_coletadas_ts: list[int],
    agora: datetime,
    cliente_r2: InterfaceClienteR2,
    url_base: str,
    atraso_retry_s: float,
) -> tuple[int, list[int], list[str]]:
    """Coleta horas novas do CPTEC/INPE MERGE nas últimas 12 horas tolerando publicação fora de ordem."""
    hora_teto = agora.replace(minute=0, second=0, microsecond=0)
    piso_retencao_ts = int((hora_teto - timedelta(hours=24)).timestamp())
    coletadas = {int(ts) for ts in horas_coletadas_ts if int(ts) >= piso_retencao_ts}
    piso_janela = hora_teto - timedelta(hours=12)

    horas: list[datetime] = []
    cur = piso_janela
    while cur <= hora_teto:
        cur_ts = int(cur.timestamp())
        ja_coletada = cur_ts in coletadas or (not coletadas and ultimo_ts > 0 and cur_ts <= ultimo_ts)
        if not ja_coletada:
            horas.append(cur)
        cur += timedelta(hours=1)
    if not horas:
        return ultimo_ts, sorted(coletadas), []

    base = url_base.rstrip("/")
    chaves_pub: list[str] = []
    maior_ts = ultimo_ts
    async with httpx.AsyncClient(timeout=30.0) as cli:
        for h_dt in horas:
            url = (
                f"{base}/{h_dt.year:04d}/{h_dt.month:02d}/{h_dt.day:02d}/"
                f"MERGE_CPTEC_{h_dt.strftime('%Y%m%d%H')}.grib2"
            )
            resp = await requisitar_com_retry(cli, "GET", url, atraso_retry_s=atraso_retry_s)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            lats, lons, mm = extrair_chuva_brasil_grib2(resp.content)
            ts_s = int(h_dt.timestamp())
            ts_us = ts_s * 1_000_000
            df = pl.DataFrame(
                {
                    "hora_fim_utc": pl.Series(np.full(len(mm), ts_us, dtype=np.int64)).cast(
                        pl.Datetime("us", "UTC")
                    ),
                    "latitude": pl.Series(lats, dtype=pl.Float32),
                    "longitude": pl.Series(lons, dtype=pl.Float32),
                    "chuva_mm": pl.Series(mm, dtype=pl.Float32),
                }
            )
            part = f"ano={h_dt.year:04d}/mes={h_dt.month:02d}/dia={h_dt.day:02d}"
            chave = f"v2/observacoes/inpe_merge/{part}/merge_{h_dt.strftime('%Y%m%d%H')}Z.parquet"
            cliente_r2.publicar_objeto(chave, _df_para_parquet_bytes(df), "application/vnd.apache.parquet")
            chaves_pub.append(chave)
            coletadas.add(ts_s)
            maior_ts = max(maior_ts, ts_s)
    return maior_ts, sorted(coletadas), chaves_pub


def _coletar_satelite_dynamical_incremental(
    fonte_id: str,
    ponteiro_ts: int,
    agora: datetime,
    cliente_r2: InterfaceClienteR2,
    abridor_zarr: Callable[[str], zarr.Group],
    cliente_drive: InterfaceClienteDrive | None = None,
    pasta_raiz_drive_id: str | None = None,
    usar_append_tar: bool = False,
) -> tuple[int, list[dict[str, object]]]:
    """Coleta quadros novos de IMERG Late (com `qualidade_imerg` + catálogo `quadros`) ou CHIRPS."""
    spec = MAPA_FONTES_DYNAMICAL[fonte_id]
    grp = abridor_zarr(spec.url_icechunk)
    tempo_s = _array_tempo_para_segundos(grp["time"])
    piso_ts = ponteiro_ts if ponteiro_ts > 0 else int((agora - timedelta(days=7 if usar_append_tar else 1)).timestamp())
    idxs = np.nonzero(tempo_s > piso_ts)[0]
    if len(idxs) == 0:
        return ponteiro_ts, []

    lats = np.asarray(grp["latitude"][:], dtype=np.float64)
    lons = np.asarray(grp["longitude"][:], dtype=np.float64)
    il = np.nonzero((lats >= BBOX_BRASIL_PARDIG["lat_min"]) & (lats <= BBOX_BRASIL_PARDIG["lat_max"]))[0]
    ix = np.nonzero((lons >= BBOX_BRASIL_PARDIG["lon_min"]) & (lons <= BBOX_BRASIL_PARDIG["lon_max"]))[0]
    y0, y1, x0, x1 = int(il.min()), int(il.max()), int(ix.min()), int(ix.max())
    lats_sub = lats[y0 : y1 + 1].astype(np.float32)
    lons_sub = lons[x0 : x1 + 1].astype(np.float32)
    passo_s = float(spec.passo_padrao_segundos or 1800)

    t_start, t_stop = int(idxs[0]), int(idxs[-1]) + 1
    mm_all = (
        np.asarray(grp["precipitation_surface"][t_start:t_stop, y0 : y1 + 1, x0 : x1 + 1], dtype=np.float32)
        * np.float32(passo_s)
    )
    tem_qualidade = "precipitation_quality_index_surface" in grp
    qual_all = (
        np.asarray(
            grp["precipitation_quality_index_surface"][t_start:t_stop, y0 : y1 + 1, x0 : x1 + 1],
            dtype=np.float32,
        )
        if tem_qualidade
        else None
    )

    por_dia: dict[date, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]] = {}
    for loc_i, g_i in enumerate(range(t_start, t_stop)):
        ts_val = int(tempo_s[g_i])
        d_utc = datetime.fromtimestamp(ts_val, tz=UTC).date()
        fatia = mm_all[loc_i]
        ry, rx = np.nonzero(np.isfinite(fatia) & (fatia > 0.0))
        q_sel = qual_all[loc_i, ry, rx] if qual_all is not None else None
        por_dia.setdefault(d_utc, []).append((ts_val, lats_sub[ry], lons_sub[rx], fatia[ry, rx], q_sel))

    resultados: list[dict[str, object]] = []
    carimbo = agora.strftime("%Y%m%dT%H%M%SZ")
    for d_utc, blocos in sorted(por_dia.items()):
        blocos_pos = [b for b in blocos if len(b[3]) > 0]
        ts_arr = np.concatenate([np.full(len(b[3]), b[0] * 1_000_000, dtype=np.int64) for b in blocos_pos]) if blocos_pos else np.empty(0, dtype=np.int64)
        lat_arr = np.concatenate([b[1] for b in blocos_pos]) if blocos_pos else np.empty(0, dtype=np.float32)
        lon_arr = np.concatenate([b[2] for b in blocos_pos]) if blocos_pos else np.empty(0, dtype=np.float32)
        mm_arr = np.concatenate([b[3] for b in blocos_pos]) if blocos_pos else np.empty(0, dtype=np.float32)
        cols_df: dict[str, object] = {
            "quadro_utc": pl.Series(ts_arr).cast(pl.Datetime("us", "UTC")),
            "latitude": pl.Series(lat_arr, dtype=pl.Float32),
            "longitude": pl.Series(lon_arr, dtype=pl.Float32),
            "chuva_mm": pl.Series(mm_arr, dtype=pl.Float32),
        }
        if qual_all is not None:
            q_arr = np.concatenate([b[4] for b in blocos_pos if b[4] is not None]) if blocos_pos else np.empty(0, dtype=np.float32)
            cols_df["qualidade_imerg"] = pl.Series(q_arr, dtype=pl.Float32)

        df = pl.DataFrame(cols_df)
        bytes_pq = _df_para_parquet_bytes(df)
        part = f"ano={d_utc.year:04d}/mes={d_utc.month:02d}/dia={d_utc.day:02d}"
        if usar_append_tar:
            chave = f"v2/observacoes/chirps_prelim/{part}/chirps_{d_utc.isoformat()}.parquet"
            res = publicar_observacao_tardia_com_append_tar(
                cliente_r2,
                cliente_drive,
                pasta_raiz_drive_id,
                d_utc,
                chave,
                bytes_pq,
                content_type="application/vnd.apache.parquet",
                agora=agora,
            )
            resultados.append(res)
        else:
            chave = f"v2/observacoes/imerg_late/{part}/imerg_{carimbo}.parquet"
            cliente_r2.publicar_objeto(chave, bytes_pq, "application/vnd.apache.parquet")
            df_quadros = pl.DataFrame(
                {
                    "quadro_utc": pl.Series([b[0] * 1_000_000 for b in blocos], dtype=pl.Int64).cast(
                        pl.Datetime("us", "UTC")
                    ),
                    "celulas_com_chuva": pl.Series([len(b[3]) for b in blocos], dtype=pl.Int32),
                }
            )
            chave_q = f"v2/observacoes/imerg_late/{part}/imerg_quadros_{carimbo}.parquet"
            cliente_r2.publicar_objeto(chave_q, _df_para_parquet_bytes(df_quadros), "application/vnd.apache.parquet")
            resultados.append({"status": "ok", "data_utc": d_utc.isoformat(), "chave": chave, "chave_quadros": chave_q})

    return int(tempo_s[t_stop - 1]), resultados


async def executar_ciclo_producao(cfg: ConfiguracaoExecucaoProducao) -> dict[str, object]:
    """Executa um tick completo de coleta incremental isolando falhas por fonte com reporte Sentry."""
    agora = cfg.agora or datetime.now(tz=UTC)
    estado = ler_json_r2(cfg.cliente_r2, CHAVE_ESTADO_COLETA_ESTENDIDA) or {
        "versao_schema": 1,
        "ponteiros_om_s3": {},
        "ponteiros_ensemble_api": {},
        "ponteiros_ensembles_open_data": {},
        "ponteiros_dynamical": {},
        "ultimo_ts_weathernext3": 0,
        "rodadas_coletadas_weathernext3": [],
        "ultimo_arquivo_glm": "",
        "ultimo_ts_inpe_merge": 0,
        "horas_coletadas_inpe_merge": [],
        "ultimo_ts_imerg_late": 0,
        "ultimo_ts_chirps_prelim": 0,
    }
    resumo: dict[str, object] = {"executado_em": agora.isoformat(), "erros": []}

    precisa_pontos = (
        cfg.incluir_open_meteo_s3
        or cfg.incluir_ensemble_api
        or cfg.incluir_ensembles_open_data
        or cfg.incluir_weathernext3
        or cfg.incluir_dynamical_ensembles
    )
    pontos_pub: list[PontoProducao] = []
    pontos_cal: list[PontoProducao] = []
    if precisa_pontos:
        pontos_pub = carregar_picos_publicos_http(cfg.url_indice_picos)
        pontos_cal = carregar_pontos_calibracao_supabase(
            cfg.supabase_url, cfg.supabase_secret_key
        )

    def _registrar_erro(contexto: str, exc: Exception) -> None:
        resumo["erros"].append({"contexto": contexto, "erro": f"{type(exc).__name__}: {exc}"})  # type: ignore[union-attr]
        relatar_erro_sentry(cfg.dsn_sentry, SERVICO_SENTRY_PRODUCAO, contexto, exc)

    # 1. Open-Meteo s3://openmeteo/data/
    if cfg.incluir_open_meteo_s3:
        pont_om: dict[str, int] = estado.setdefault("ponteiros_om_s3", {})  # type: ignore[assignment]
        publicados_om: list[str] = []
        with tempfile.TemporaryDirectory() as tmp_grades:
            dir_g = Path(tmp_grades)
            for spec in cfg.fontes_open_meteo_s3:
                try:
                    r = await coletar_modelo_open_meteo_data_s3(
                        spec=spec,
                        ultimo_init_ts=int(pont_om.get(spec.modelo_id, 0)),
                        pontos_publicos=pontos_pub,
                        pontos_calibracao=pontos_cal,
                        cliente_r2=cfg.cliente_r2,
                        dir_cache_grades=dir_g,
                        url_base_s3=cfg.url_openmeteo_s3,
                        atraso_retry_s=cfg.atraso_retry_s,
                    )
                    if r["status"] == "ok":
                        pont_om[spec.modelo_id] = int(r["init_ts"])  # type: ignore[arg-type]
                        publicados_om.append(spec.modelo_id)
                except Exception as exc:
                    _registrar_erro(f"open_meteo_s3:{spec.modelo_id}", exc)
        resumo["open_meteo_s3_publicados"] = publicados_om

    # 2. Ensemble API (via proxy vm-servicos em micro-lotes espaçados)
    if cfg.incluir_ensemble_api:
        pont_ens: dict[str, int] = estado.setdefault("ponteiros_ensemble_api", {})  # type: ignore[assignment]
        publicados_ens: list[str] = []
        for spec_e in cfg.fontes_ensemble_api:
            try:
                r = await coletar_modelo_ensemble_api(
                    spec=spec_e,
                    ultimo_init_ts=int(pont_ens.get(spec_e.fonte_id, 0)),
                    pontos_publicos=pontos_pub,
                    pontos_calibracao=pontos_cal,
                    cliente_r2=cfg.cliente_r2,
                    url_ensemble_api=cfg.url_ensemble_api,
                    token_proxy=cfg.token_ensemble_proxy,
                    cf_access_client_id=cfg.cf_access_client_id_ensemble_proxy,
                    cf_access_client_secret=cfg.cf_access_client_secret_ensemble_proxy,
                    url_base_s3=cfg.url_openmeteo_s3,
                    pausa_entre_lotes_s=cfg.pausa_ensemble_api_s,
                    atraso_retry_s=cfg.atraso_retry_s,
                    atraso_429_s=cfg.atraso_429_s,
                )
                if r["status"] == "ok":
                    pont_ens[spec_e.fonte_id] = int(r["init_ts"])  # type: ignore[arg-type]
                    publicados_ens.append(spec_e.fonte_id)
            except Exception as exc:
                _registrar_erro(f"ensemble_api:{spec_e.fonte_id}", exc)
        resumo["ensemble_api_publicados"] = publicados_ens

    # 2b. Ensembles diretos em buckets públicos Open Data (AWS + ECMWF GCS)
    if cfg.incluir_ensembles_open_data:
        pont_od: dict[str, int] = estado.setdefault("ponteiros_ensembles_open_data", {})  # type: ignore[assignment]
        publicados_od: list[str] = []
        for fid_od in cfg.fontes_ensembles_open_data:
            try:
                r_od = await coletar_fonte_ensemble_open_data(
                    fonte_id=fid_od,
                    ultimo_init_ts=int(pont_od.get(fid_od, 0)),
                    pontos_publicos=pontos_pub,
                    pontos_calibracao=pontos_cal,
                    cliente_r2=cfg.cliente_r2,
                    url_aigefs_s3=cfg.url_aigefs_s3,
                    url_gefs_s3=cfg.url_gefs_s3,
                    url_ecmwf_gcs=cfg.url_ecmwf_gcs,
                    url_ukmo_mogreps_s3=cfg.url_ukmo_mogreps_s3,
                    agora=agora,
                    atraso_retry_s=cfg.atraso_retry_s,
                )
                if r_od["status"] == "ok":
                    pont_od[fid_od] = int(r_od["init_ts"])  # type: ignore[arg-type]
                    publicados_od.append(fid_od)
            except Exception as exc:
                _registrar_erro(f"open_data_ensemble:{fid_od}", exc)
        resumo["ensembles_open_data_publicados"] = publicados_od

    # 2c. Google DeepMind WeatherNext 3 (0,10°, GCS Zarr v3 — $0,00)
    if cfg.incluir_weathernext3:
        try:
            provedor_wn3 = cfg.provedor_token_weathernext3
            if provedor_wn3 is None:
                provedor_wn3 = criar_provedor_token_service_account(
                    cfg.gcp_weathernext_sa_json or ""
                )
            coletadas_prev = [
                int(ts)
                for ts in estado.get("rodadas_coletadas_weathernext3", [])  # type: ignore[union-attr]
            ]
            r_wn3 = await coletar_weathernext3_producao(
                rodadas_coletadas_ts=coletadas_prev,
                pontos_publicos=pontos_pub,
                pontos_calibracao=pontos_cal,
                cliente_r2=cfg.cliente_r2,
                provedor_token=provedor_wn3,
                variaveis=cfg.variaveis_weathernext3,
                url_stats_base=cfg.url_weathernext3_gcs,
                url_spatial_meta=cfg.url_weathernext3_spatial_meta,
                agora=agora,
                atraso_retry_s=cfg.atraso_retry_s,
            )
            estado["rodadas_coletadas_weathernext3"] = r_wn3["rodadas_coletadas_ts"]
            estado["ultimo_ts_weathernext3"] = max(
                int(estado.get("ultimo_ts_weathernext3", 0)),  # type: ignore[arg-type]
                int(r_wn3["ultimo_init_ts"]),  # type: ignore[arg-type]
            )
            resumo["weathernext3_rodadas"] = r_wn3["rodadas_publicadas"]
        except Exception as exc:
            _registrar_erro("weathernext_3", exc)

    # 3. Ensembles Dynamical.org (IFS-ENS 51, AIFS-ENS 51, GEFS 31)
    if cfg.incluir_dynamical_ensembles:
        pont_dyn: dict[str, int] = estado.setdefault("ponteiros_dynamical", {})  # type: ignore[assignment]
        publicados_dyn: dict[str, int] = {}
        for fid in cfg.fontes_dynamical_ensembles:
            try:
                novo_ts, chaves = _coletar_dynamical_ensemble_incremental(
                    fid,
                    int(pont_dyn.get(fid, 0)),
                    pontos_pub,
                    pontos_cal,
                    cfg.cliente_r2,
                    cfg.abridor_zarr,
                    agora,
                )
                pont_dyn[fid] = novo_ts
                publicados_dyn[fid] = len(chaves)
            except Exception as exc:
                _registrar_erro(f"dynamical:{fid}", exc)
        resumo["dynamical_ensembles_chaves"] = publicados_dyn

    # 4. NOAA GOES-19 GLM (raios reais)
    if cfg.incluir_goes19_glm:
        try:
            nova_chave, chaves_glm = await _coletar_goes19_glm_incremental(
                str(estado.get("ultimo_arquivo_glm", "")),
                agora,
                cfg.cliente_r2,
                cfg.url_goes19_s3,
                cfg.atraso_retry_s,
            )
            estado["ultimo_arquivo_glm"] = nova_chave
            resumo["goes19_glm_chaves"] = len(chaves_glm)
        except Exception as exc:
            _registrar_erro("goes19_glm", exc)

    # 5. CPTEC / INPE MERGE (chuva horária)
    if cfg.incluir_inpe_merge:
        try:
            horas_prev_m = [
                int(ts)
                for ts in estado.get("horas_coletadas_inpe_merge", [])  # type: ignore[union-attr]
            ]
            novo_ts_m, horas_col_m, chaves_m = await _coletar_inpe_merge_incremental(
                int(estado.get("ultimo_ts_inpe_merge", 0)),
                horas_prev_m,
                agora,
                cfg.cliente_r2,
                cfg.url_inpe_merge,
                cfg.atraso_retry_s,
            )
            estado["ultimo_ts_inpe_merge"] = novo_ts_m
            estado["horas_coletadas_inpe_merge"] = horas_col_m
            resumo["inpe_merge_chaves"] = len(chaves_m)
        except Exception as exc:
            _registrar_erro("inpe_merge", exc)

    # 6. NASA GPM IMERG Late (satélite 30 min -> R2)
    if cfg.incluir_imerg_late:
        try:
            novo_ts_im, res_im = _coletar_satelite_dynamical_incremental(
                "nasa_imerg_late",
                int(estado.get("ultimo_ts_imerg_late", 0)),
                agora,
                cfg.cliente_r2,
                cfg.abridor_zarr,
            )
            estado["ultimo_ts_imerg_late"] = novo_ts_im
            resumo["imerg_late_dias"] = len(res_im)
        except Exception as exc:
            _registrar_erro("imerg_late", exc)

    # 7. UCSB CHIRPS Preliminary (diário -> R2 ou append no .tar do Google Drive)
    if cfg.incluir_chirps_prelim:
        try:
            novo_ts_ch, res_ch = _coletar_satelite_dynamical_incremental(
                "ucsb_chirps_prelim",
                int(estado.get("ultimo_ts_chirps_prelim", 0)),
                agora,
                cfg.cliente_r2,
                cfg.abridor_zarr,
                cliente_drive=cfg.cliente_drive,
                pasta_raiz_drive_id=cfg.pasta_raiz_drive_id,
                usar_append_tar=True,
            )
            estado["ultimo_ts_chirps_prelim"] = novo_ts_ch
            resumo["chirps_prelim"] = res_ch
        except Exception as exc:
            _registrar_erro("chirps_prelim", exc)

    estado["atualizado_em"] = agora.isoformat()
    salvar_json_r2(cfg.cliente_r2, CHAVE_ESTADO_COLETA_ESTENDIDA, estado)
    return resumo
