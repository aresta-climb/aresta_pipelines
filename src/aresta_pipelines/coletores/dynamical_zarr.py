# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor de ensembles, determinísticos e observações de satélite via Dynamical.org (Icechunk/Zarr v3).

Cobre em formato nativo Zarr v3 (`$0,00`, sem GRIB2):
- Ensembles completos: `ecmwf_ifs_ens` (51 membros), `ecmwf_aifs_ens` (51 membros IA),
  `noaa_gefs` (31 membros) — agregando na leitura média, spread, quantis `p10..p90` e
  probabilidades diretas de chuva (`>= 0,2 / 2 / 10 mm`) nos pontos do Recorte A.
- Complemento determinístico de setembro (`09-01..09-24`): `noaa_gfs_setembro` e
  `ecmwf_aifs_single_setembro`.
- Observações de satélite no Brasil inteiro para cross-validação de pluviômetros:
  `nasa_imerg_late` (`0,10°`, 30 min + índice de qualidade) e `ucsb_chirps_prelim` (`0,05°`, diário).
"""

from __future__ import annotations

import calendar
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import icechunk
import numpy as np
import polars as pl
import zarr

from aresta_pipelines.configuracao import (
    BBOX_BRASIL_PARDIG,
    DIR_PARQUET_MALHA,
    DIR_PARQUET_OBSERVACOES,
    DIR_PARQUET_PREVISOES,
    HORIZONTE_ANALISE_HORAS,
    MAPA_FONTES_DYNAMICAL,
    DefinicaoFonteDynamical,
)


def abrir_grupo_icechunk_http(
    url_icechunk: str,
    proxy_url: str | None = None,
) -> zarr.Group:  # pragma: no cover
    """Abre um repositório Icechunk público somente leitura via HTTPS (com `proxy_url` opcional)."""
    opts = {"proxy_url": proxy_url} if proxy_url else None
    repo = icechunk.Repository.open(icechunk.http_storage(url_icechunk, opts=opts))
    sessao = repo.readonly_session("main")
    return zarr.open_group(sessao.store, mode="r")


def _array_tempo_para_segundos(arr_zarr: zarr.Array) -> np.ndarray:
    """Converte o eixo temporal Zarr (`init_time`, `time` ou `lead_time`) para segundos inteiros."""
    valores = np.asarray(arr_zarr[:], dtype=np.int64)
    unidade = str(arr_zarr.attrs.get("units", "seconds")).lower()
    if "nanosecond" in unidade:
        return valores // 1_000_000_000
    if "day" in unidade:
        return valores * 86_400
    return valores


def _mapear_eixo_mais_proximo(eixo: np.ndarray, alvos: np.ndarray) -> np.ndarray:
    """Mapeia coordenadas `alvos` para o índice mais próximo em `eixo` (crescente ou decrescente)."""
    eixo_f = np.asarray(eixo, dtype=np.float64)
    alvos_f = np.asarray(alvos, dtype=np.float64)
    if eixo_f[0] > eixo_f[-1]:
        eixo_cres = eixo_f[::-1]
        pos = np.searchsorted(eixo_cres, alvos_f)
        pos = np.clip(pos, 0, len(eixo_cres) - 1)
        pos_ant = np.clip(pos - 1, 0, len(eixo_cres) - 1)
        melhor = np.where(
            np.abs(eixo_cres[pos_ant] - alvos_f) < np.abs(eixo_cres[pos] - alvos_f),
            pos_ant,
            pos,
        )
        return (len(eixo_f) - 1 - melhor).astype(np.int32)
    pos = np.searchsorted(eixo_f, alvos_f)
    pos = np.clip(pos, 0, len(eixo_f) - 1)
    pos_ant = np.clip(pos - 1, 0, len(eixo_f) - 1)
    return np.where(
        np.abs(eixo_f[pos_ant] - alvos_f) < np.abs(eixo_f[pos] - alvos_f),
        pos_ant,
        pos,
    ).astype(np.int32)


def _ler_bloco_previsao_normalizado(
    arr: zarr.Array,
    idx_init: int,
    n_leads: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    eh_ensemble: bool,
) -> np.ndarray:
    """Lê o recorte do Brasil e padroniza eixos para `(lead, membro, y, x)` ou `(lead, y, x)`."""
    dims = tuple(arr.metadata.dimension_names or ())
    if eh_ensemble:
        if dims == ("init_time", "ensemble_member", "lead_time", "latitude", "longitude"):
            bruto = np.asarray(
                arr[idx_init, :, :n_leads, y0 : y1 + 1, x0 : x1 + 1], dtype=np.float32
            )
            return np.transpose(bruto, (1, 0, 2, 3))
        return np.asarray(
            arr[idx_init, :n_leads, :, y0 : y1 + 1, x0 : x1 + 1], dtype=np.float32
        )
    return np.asarray(arr[idx_init, :n_leads, y0 : y1 + 1, x0 : x1 + 1], dtype=np.float32)


def _resumir_membros_sem_warning(
    mat_t_m_c: np.ndarray,
    quantis: tuple[float, ...] = (),
) -> tuple[np.ndarray, np.ndarray, dict[float, np.ndarray]]:
    """Calcula média, desvio padrão e quantis no eixo dos membros `(T, M, C)` tratando fatias NaN."""
    n_t, _, n_c = mat_t_m_c.shape
    media = np.full((n_t, n_c), np.nan, dtype=np.float32)
    spread = np.full((n_t, n_c), np.nan, dtype=np.float32)
    mapa_q = {q: np.full((n_t, n_c), np.nan, dtype=np.float32) for q in quantis}

    for t in range(n_t):
        fatia = mat_t_m_c[t]  # (M, C)
        finitos = np.isfinite(fatia)
        if not np.any(finitos):
            continue
        col_validas = np.any(finitos, axis=0)
        sub = fatia[:, col_validas]
        media[t, col_validas] = np.nanmean(sub, axis=0).astype(np.float32)
        spread[t, col_validas] = np.nanstd(sub, axis=0).astype(np.float32)
        if quantis:
            qs = np.nanpercentile(sub, list(quantis), axis=0).astype(np.float32)
            for idx_q, q in enumerate(quantis):
                mapa_q[q][t, col_validas] = qs[idx_q]
    return media, spread, mapa_q


def _calcular_probabilidade_limiar(mat_t_m_c: np.ndarray, limiar: float) -> np.ndarray:
    """Calcula a fração de membros finitos `>= limiar` no formato `(T, C)`."""
    finitos = np.isfinite(mat_t_m_c)
    contagem = np.sum(finitos, axis=1)
    acima = np.sum(finitos & (mat_t_m_c >= limiar), axis=1)
    saida = np.full(contagem.shape, np.nan, dtype=np.float32)
    mascara = contagem > 0
    saida[mascara] = (acima[mascara] / contagem[mascara]).astype(np.float32)
    return saida


def _converter_precipitacao_para_mm(arr: np.ndarray, dt_segundos: np.ndarray) -> np.ndarray:
    """Converte taxa média `kg m^-2 s^-1` (`mm/s`) em acumulado `mm` por passo de `lead_time`."""
    forma_dt = (len(dt_segundos),) + (1,) * (arr.ndim - 1)
    dt_f = dt_segundos.reshape(forma_dt).astype(np.float32)
    mm = arr * dt_f
    return np.where(np.isfinite(mm) & (mm < 0.0), np.float32(0.0), mm)


def coletar_dia_previsao_dynamical(
    fonte_id: str,
    dia: date,
    horizonte_horas: int = HORIZONTE_ANALISE_HORAS,
    caminho_celulas: Path | None = None,
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
    grupo: zarr.Group | None = None,
    abridor_zarr: Callable[[str], zarr.Group] = abrir_grupo_icechunk_http,
    especificacao_override: DefinicaoFonteDynamical | None = None,
) -> dict[str, object]:
    """Extrai todas as rodadas de `dia` de um ensemble ou determinístico da Dynamical.org."""
    spec = especificacao_override or MAPA_FONTES_DYNAMICAL[fonte_id]
    eh_ensemble = spec.tipo == "ensemble"
    base = dir_saida or (DIR_PARQUET_PREVISOES / "dynamical" / f"modelo={fonte_id}")
    pasta = base / f"ano={dia.year:04d}" / f"mes={dia.month:02d}" / f"dia={dia.day:02d}"
    arq_saida = pasta / "dados.parquet"

    if not sobrescrever and arq_saida.exists():
        return {
            "fonte_id": fonte_id,
            "dia": dia.isoformat(),
            "status": "ja_existente",
            "tamanho_bytes": arq_saida.stat().st_size,
        }

    arq_cel = caminho_celulas or (
        DIR_PARQUET_MALHA / "celulas_por_modelo" / "ecmwf_ifs025.parquet"
    )
    df_cel = pl.read_parquet(arq_cel).sort(["idx_y", "idx_x"])
    celula_ids = df_cel["celula_id"].to_list()
    lats_alvo = df_cel["lat_celula"].to_numpy()
    lons_alvo = df_cel["lon_celula"].to_numpy()
    n_cel = len(celula_ids)

    grp = grupo if grupo is not None else abridor_zarr(spec.url_icechunk)
    init_s = _array_tempo_para_segundos(grp["init_time"])
    t_ini = int(datetime(dia.year, dia.month, dia.day, 0, 0, tzinfo=UTC).timestamp())
    t_fim = int(
        (datetime(dia.year, dia.month, dia.day, 0, 0, tzinfo=UTC) + timedelta(days=1)).timestamp()
    )
    idxs_init = [int(i) for i in np.nonzero((init_s >= t_ini) & (init_s < t_fim))[0]]
    if not idxs_init:
        return {"fonte_id": fonte_id, "dia": dia.isoformat(), "status": "sem_rodadas", "rodadas": 0}

    lead_s = _array_tempo_para_segundos(grp["lead_time"])
    leads_validos = np.nonzero(lead_s <= horizonte_horas * 3600)[0]
    n_leads = int(len(leads_validos))
    lead_s_sub = lead_s[:n_leads]
    lead_h_arr = np.round(lead_s_sub / 3600.0).astype(np.int16)
    dt_segundos = np.zeros(n_leads, dtype=np.int64)
    if n_leads > 1:
        dt_segundos[1:] = np.diff(lead_s_sub)

    ys_cel = _mapear_eixo_mais_proximo(grp["latitude"][:], lats_alvo)
    xs_cel = _mapear_eixo_mais_proximo(grp["longitude"][:], lons_alvo)
    y0, y1 = int(ys_cel.min()), int(ys_cel.max())
    x0, x1 = int(xs_cel.min()), int(xs_cel.max())
    ry = ys_cel - y0
    rx = xs_cel - x0

    vars_presentes = [v for v in spec.variaveis if v in grp]
    dfs_rodadas: list[pl.DataFrame] = []
    rodadas_utc: list[str] = []

    for idx_init in idxs_init:
        ref_s = int(init_s[idx_init])
        ref_dt = datetime.fromtimestamp(ref_s, tz=UTC)
        rodadas_utc.append(ref_dt.strftime("%H%MZ"))

        extraidos: dict[str, np.ndarray] = {}
        for var in vars_presentes:
            bloco = _ler_bloco_previsao_normalizado(
                grp[var], idx_init, n_leads, y0, y1, x0, x1, eh_ensemble
            )
            extraidos[var] = bloco[:, :, ry, rx] if eh_ensemble else bloco[:, ry, rx]

        total_rows = n_cel * n_leads
        ref_us = ref_s * 1_000_000
        valid_us = (ref_s + lead_s_sub) * 1_000_000
        colunas: dict[str, object] = {
            "reference_time_utc": pl.Series(np.full(total_rows, ref_us, dtype=np.int64)).cast(
                pl.Datetime("us", "UTC")
            ),
            "valid_time_utc": pl.Series(np.tile(valid_us, n_cel)).cast(pl.Datetime("us", "UTC")),
            "lead_hours": pl.Series(np.tile(lead_h_arr, n_cel), dtype=pl.Int16),
            "celula_id": pl.Series(np.repeat(celula_ids, n_leads), dtype=pl.String),
        }

        def _achatar(mat_t_c: np.ndarray) -> pl.Series:
            return pl.Series(np.ascontiguousarray(mat_t_c.T).ravel(), dtype=pl.Float32)

        if eh_ensemble:
            if "precipitation_surface" in extraidos:
                mm = _converter_precipitacao_para_mm(extraidos["precipitation_surface"], dt_segundos)
                med, spr, qs = _resumir_membros_sem_warning(mm, (10.0, 25.0, 50.0, 75.0, 90.0))
                colunas["chuva_mm"] = _achatar(med)
                colunas["chuva_spread_mm"] = _achatar(spr)
                colunas["chuva_p10_mm"] = _achatar(qs[10.0])
                colunas["chuva_p25_mm"] = _achatar(qs[25.0])
                colunas["chuva_p50_mm"] = _achatar(qs[50.0])
                colunas["chuva_p75_mm"] = _achatar(qs[75.0])
                colunas["chuva_p90_mm"] = _achatar(qs[90.0])
                colunas["prob_chuva_0p2mm"] = _achatar(_calcular_probabilidade_limiar(mm, 0.2))
                colunas["prob_chuva_2mm"] = _achatar(_calcular_probabilidade_limiar(mm, 2.0))
                colunas["prob_chuva_10mm"] = _achatar(_calcular_probabilidade_limiar(mm, 10.0))

            if "temperature_2m" in extraidos:
                med, spr, qs = _resumir_membros_sem_warning(
                    extraidos["temperature_2m"], (10.0, 50.0, 90.0)
                )
                colunas["temp_c"] = _achatar(med)
                colunas["temp_spread_c"] = _achatar(spr)
                colunas["temp_p10_c"] = _achatar(qs[10.0])
                colunas["temp_p50_c"] = _achatar(qs[50.0])
                colunas["temp_p90_c"] = _achatar(qs[90.0])

            if "dew_point_temperature_2m" in extraidos:
                med, spr, _ = _resumir_membros_sem_warning(extraidos["dew_point_temperature_2m"])
                colunas["ponto_orvalho_c"] = _achatar(med)
                colunas["ponto_orvalho_spread_c"] = _achatar(spr)

            if "relative_humidity_2m" in extraidos:
                med, spr, _ = _resumir_membros_sem_warning(extraidos["relative_humidity_2m"])
                colunas["umidade_relativa_pct"] = _achatar(med)
                colunas["umidade_relativa_spread_pct"] = _achatar(spr)

            if "wind_u_10m" in extraidos and "wind_v_10m" in extraidos:
                u_m = extraidos["wind_u_10m"]
                v_m = extraidos["wind_v_10m"]
                vel_kmh = np.hypot(u_m, v_m) * np.float32(3.6)
                vel_med, _, vel_q = _resumir_membros_sem_warning(vel_kmh, (90.0,))
                u_med, _, _ = _resumir_membros_sem_warning(u_m)
                v_med, _, _ = _resumir_membros_sem_warning(v_m)
                dir_g = (np.degrees(np.arctan2(-u_med, -v_med)) + 360.0) % 360.0
                colunas["vento_u_ms"] = _achatar(u_med)
                colunas["vento_v_ms"] = _achatar(v_med)
                colunas["vento_kmh"] = _achatar(vel_med)
                colunas["vento_p90_kmh"] = _achatar(vel_q[90.0])
                colunas["vento_dir_graus"] = _achatar(dir_g.astype(np.float32))

            for var_raj in ("wind_gust_10m", "wind_gust_surface"):
                if var_raj in extraidos:
                    raj_kmh = extraidos[var_raj] * np.float32(3.6)
                    med, _, qs = _resumir_membros_sem_warning(raj_kmh, (90.0,))
                    colunas["rajada_kmh"] = _achatar(med)
                    colunas["rajada_p90_kmh"] = _achatar(qs[90.0])

            if "total_cloud_cover_atmosphere" in extraidos:
                med, _, _ = _resumir_membros_sem_warning(extraidos["total_cloud_cover_atmosphere"])
                colunas["cobertura_nuvens_pct"] = _achatar(med)

            if "downward_short_wave_radiation_flux_surface" in extraidos:
                med, _, _ = _resumir_membros_sem_warning(
                    extraidos["downward_short_wave_radiation_flux_surface"]
                )
                colunas["radiacao_solar_wm2"] = _achatar(med)

            if "pressure_reduced_to_mean_sea_level" in extraidos:
                med, _, _ = _resumir_membros_sem_warning(
                    extraidos["pressure_reduced_to_mean_sea_level"] / np.float32(100.0)
                )
                colunas["pressao_nivel_mar_hpa"] = _achatar(med)
        else:
            if "precipitation_surface" in extraidos:
                mm = _converter_precipitacao_para_mm(extraidos["precipitation_surface"], dt_segundos)
                colunas["chuva_mm"] = _achatar(mm)
            if "temperature_2m" in extraidos:
                colunas["temp_c"] = _achatar(extraidos["temperature_2m"])
            if "dew_point_temperature_2m" in extraidos:
                colunas["ponto_orvalho_c"] = _achatar(extraidos["dew_point_temperature_2m"])
            if "relative_humidity_2m" in extraidos:
                colunas["umidade_relativa_pct"] = _achatar(extraidos["relative_humidity_2m"])
            if "wind_u_10m" in extraidos and "wind_v_10m" in extraidos:
                u_d = extraidos["wind_u_10m"]
                v_d = extraidos["wind_v_10m"]
                dir_g = (np.degrees(np.arctan2(-u_d, -v_d)) + 360.0) % 360.0
                colunas["vento_u_ms"] = _achatar(u_d)
                colunas["vento_v_ms"] = _achatar(v_d)
                colunas["vento_kmh"] = _achatar(np.hypot(u_d, v_d) * np.float32(3.6))
                colunas["vento_dir_graus"] = _achatar(dir_g.astype(np.float32))
            if "total_cloud_cover_atmosphere" in extraidos:
                colunas["cobertura_nuvens_pct"] = _achatar(extraidos["total_cloud_cover_atmosphere"])
            if "downward_short_wave_radiation_flux_surface" in extraidos:
                colunas["radiacao_solar_wm2"] = _achatar(
                    extraidos["downward_short_wave_radiation_flux_surface"]
                )
            if "pressure_reduced_to_mean_sea_level" in extraidos:
                colunas["pressao_nivel_mar_hpa"] = _achatar(
                    extraidos["pressure_reduced_to_mean_sea_level"] / np.float32(100.0)
                )

        dfs_rodadas.append(pl.DataFrame(colunas))

    df_dia = pl.concat(dfs_rodadas, how="vertical")
    pasta.mkdir(parents=True, exist_ok=True)
    tmp = pasta / "dados.parquet.tmp"
    df_dia.write_parquet(tmp, compression="zstd", compression_level=5)
    tmp.replace(arq_saida)

    return {
        "fonte_id": fonte_id,
        "dia": dia.isoformat(),
        "status": "ok",
        "rodadas": len(dfs_rodadas),
        "rodadas_utc": rodadas_utc,
        "celulas": n_cel,
        "total_linhas": df_dia.height,
        "tamanho_bytes": arq_saida.stat().st_size,
    }


def coletar_mes_observacao_dynamical(
    fonte_id: str,
    ano: int,
    mes: int,
    data_inicio: date | None = None,
    data_fim: date | None = None,
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
    grupo: zarr.Group | None = None,
    abridor_zarr: Callable[[str], zarr.Group] = abrir_grupo_icechunk_http,
    especificacao_override: DefinicaoFonteDynamical | None = None,
) -> dict[str, object]:
    """Baixa 1 mês de observação de satélite (IMERG Late ou CHIRPS) para o Brasil inteiro em formato esparso."""
    spec = especificacao_override or MAPA_FONTES_DYNAMICAL[fonte_id]
    base = dir_saida or (DIR_PARQUET_OBSERVACOES / fonte_id)
    pasta = base / f"ano={ano:04d}" / f"mes={mes:02d}"
    arq_dados = pasta / "dados.parquet"
    arq_quadros = pasta / "quadros.parquet"

    if not sobrescrever and arq_dados.exists() and arq_quadros.exists():
        return {
            "fonte_id": fonte_id,
            "mes": f"{ano:04d}-{mes:02d}",
            "status": "ja_existente",
            "tamanho_bytes": arq_dados.stat().st_size + arq_quadros.stat().st_size,
        }

    ultimo_dia = calendar.monthrange(ano, mes)[1]
    d_ini = max(date(ano, mes, 1), data_inicio or date(ano, mes, 1))
    d_fim = min(date(ano, mes, ultimo_dia), data_fim or date(ano, mes, ultimo_dia))

    grp = grupo if grupo is not None else abridor_zarr(spec.url_icechunk)
    tempo_s = _array_tempo_para_segundos(grp["time"])
    t0_s = int(datetime(d_ini.year, d_ini.month, d_ini.day, 0, 0, tzinfo=UTC).timestamp())
    t1_s = int(
        (datetime(d_fim.year, d_fim.month, d_fim.day, 0, 0, tzinfo=UTC) + timedelta(days=1)).timestamp()
    )
    idxs_t = np.nonzero((tempo_s >= t0_s) & (tempo_s < t1_s))[0]
    if len(idxs_t) == 0:
        return {
            "fonte_id": fonte_id,
            "mes": f"{ano:04d}-{mes:02d}",
            "status": "sem_dados",
            "quadros": 0,
        }

    lats = np.asarray(grp["latitude"][:], dtype=np.float64)
    lons = np.asarray(grp["longitude"][:], dtype=np.float64)
    idxs_lat = np.nonzero(
        (lats >= BBOX_BRASIL_PARDIG["lat_min"]) & (lats <= BBOX_BRASIL_PARDIG["lat_max"])
    )[0]
    idxs_lon = np.nonzero(
        (lons >= BBOX_BRASIL_PARDIG["lon_min"]) & (lons <= BBOX_BRASIL_PARDIG["lon_max"])
    )[0]
    y0, y1 = int(idxs_lat.min()), int(idxs_lat.max())
    x0, x1 = int(idxs_lon.min()), int(idxs_lon.max())
    lats_sub = lats[y0 : y1 + 1].astype(np.float32)
    lons_sub = lons[x0 : x1 + 1].astype(np.float32)

    t_start, t_stop = int(idxs_t[0]), int(idxs_t[-1]) + 1
    passo_s = float(spec.passo_padrao_segundos or 1800)
    prec = np.asarray(
        grp["precipitation_surface"][t_start:t_stop, y0 : y1 + 1, x0 : x1 + 1],
        dtype=np.float32,
    )
    mm_all = prec * np.float32(passo_s)

    tem_qualidade = "precipitation_quality_index_surface" in grp
    qual_all = (
        np.asarray(
            grp["precipitation_quality_index_surface"][t_start:t_stop, y0 : y1 + 1, x0 : x1 + 1],
            dtype=np.float32,
        )
        if tem_qualidade
        else None
    )

    ts_quadros: list[datetime] = []
    n_pos_quadros: list[int] = []
    col_ts: list[np.ndarray] = []
    col_lat: list[np.ndarray] = []
    col_lon: list[np.ndarray] = []
    col_mm: list[np.ndarray] = []
    col_qual: list[np.ndarray] = []

    for i_local, idx_global in enumerate(range(t_start, t_stop)):
        ts_dt = datetime.fromtimestamp(int(tempo_s[idx_global]), tz=UTC)
        ts_quadros.append(ts_dt)
        fatia = mm_all[i_local]
        mascara = np.isfinite(fatia) & (fatia > 0.0)
        ry, rx = np.nonzero(mascara)
        n_pos = int(ry.size)
        n_pos_quadros.append(n_pos)
        if n_pos > 0:
            us = int(tempo_s[idx_global]) * 1_000_000
            col_ts.append(np.full(n_pos, us, dtype=np.int64))
            col_lat.append(lats_sub[ry])
            col_lon.append(lons_sub[rx])
            col_mm.append(fatia[ry, rx])
            if qual_all is not None:
                col_qual.append(qual_all[i_local, ry, rx])

    pasta.mkdir(parents=True, exist_ok=True)
    df_quadros = pl.DataFrame(
        {
            "quadro_utc": ts_quadros,
            "celulas_com_chuva": n_pos_quadros,
        },
        schema={
            "quadro_utc": pl.Datetime("us", "UTC"),
            "celulas_com_chuva": pl.Int32,
        },
    )

    if col_ts:
        cols_d: dict[str, object] = {
            "quadro_utc": pl.Series(np.concatenate(col_ts)).cast(pl.Datetime("us", "UTC")),
            "latitude": pl.Series(np.concatenate(col_lat), dtype=pl.Float32),
            "longitude": pl.Series(np.concatenate(col_lon), dtype=pl.Float32),
            "chuva_mm": pl.Series(np.concatenate(col_mm), dtype=pl.Float32),
        }
        if qual_all is not None:
            cols_d["qualidade_imerg"] = pl.Series(np.concatenate(col_qual), dtype=pl.Float32)
        df_dados = pl.DataFrame(cols_d)
    else:
        schema_vazio: dict[str, object] = {
            "quadro_utc": pl.Datetime("us", "UTC"),
            "latitude": pl.Float32,
            "longitude": pl.Float32,
            "chuva_mm": pl.Float32,
        }
        if qual_all is not None:
            schema_vazio["qualidade_imerg"] = pl.Float32
        df_dados = pl.DataFrame(schema=schema_vazio)

    tmp_q = pasta / "quadros.parquet.tmp"
    tmp_d = pasta / "dados.parquet.tmp"
    df_quadros.write_parquet(tmp_q, compression="zstd")
    df_dados.write_parquet(tmp_d, compression="zstd", compression_level=6)
    tmp_q.replace(arq_quadros)
    tmp_d.replace(arq_dados)

    return {
        "fonte_id": fonte_id,
        "mes": f"{ano:04d}-{mes:02d}",
        "status": "ok",
        "quadros": len(ts_quadros),
        "linhas_positivas": df_dados.height,
        "tamanho_bytes": arq_dados.stat().st_size + arq_quadros.stat().st_size,
    }
