# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Constantes canônicas, diretórios locais e catálogos de fontes do Recorte A."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

RAIZ_REPOSITORIO = Path(__file__).resolve().parents[2]
DIR_DADOS = RAIZ_REPOSITORIO / "dados"
DIR_BRUTOS = DIR_DADOS / "brutos"
DIR_BRUTOS_INMET = DIR_BRUTOS / "inmet"
DIR_BRUTOS_CEMADEN_MANUAL = DIR_BRUTOS / "cemaden_manual"
DIR_BRUTOS_CATALOGOS = DIR_BRUTOS / "catalogos"
DIR_BRUTOS_GRADES = DIR_BRUTOS / "grades_estaticas"
DIR_PARQUET = DIR_DADOS / "parquet"
DIR_PARQUET_MALHA = DIR_PARQUET / "malha"
DIR_PARQUET_OBSERVACOES = DIR_PARQUET / "observacoes"
DIR_PARQUET_PREVISOES = DIR_PARQUET / "previsoes"
DIR_PILOTO = DIR_DADOS / "piloto"
DIR_ESTADO = DIR_DADOS / "estado"
DIR_RELATORIOS = DIR_DADOS / "relatorios"

# Recorte A: 4 meses (2026-09-01 a 2026-12-27)
DATA_INICIO_RECORTE_A = date(2026, 9, 1)
DATA_FIM_RECORTE_A = date(2026, 12, 27)
DIA_PILOTO_PADRAO = date(2026, 12, 20)

# Recorte geográfico do Brasil para o PARDIG-NRT (chuva 15 min, 0,10°)
BBOX_BRASIL_PARDIG = {
    "lat_min": -34.0,
    "lat_max": 5.5,
    "lon_min": -74.0,
    "lon_max": -34.5,
}

# URLs e identificadores oficiais
URL_INDICE_PICOS = "https://serving.arestaclimb.com/v4/indice.binarypb"
URL_INMET_2026_ZIP = "https://portal.inmet.gov.br/uploads/dadoshistoricos/2026.zip"
URL_OPENMETEO_S3 = "https://openmeteo.s3.amazonaws.com"
URL_PARDIG_NRT_BASE = "https://storage.googleapis.com/pardig_1/NRT/zarr/2026_to_present"

# WeatherNext 3 (BigQuery + GCS Zarr v3 sem Requester Pays)
PROJETO_GCP_WEATHERNEXT = "app-escalada-croquis"
TABELA_BQ_WEATHERNEXT = "app-escalada-croquis.weathernext_3.weathernext_3_0_0_0p1deg"
URI_GCS_WEATHERNEXT_STATISTICS = "gs://weathernext_3_0_0_statistics/zarr/predictions.zarr"

# Horizonte máximo padrão para análise (5 dias = 120 h cobre +1..6h, +6..24h, +24..72h e +72..120h;
# mantemos até 168 h = 7 dias para suportar também acumulados de 72 h até o fim do horizonte de 5 dias).
HORIZONTE_ANALISE_HORAS = 168

# Variáveis de superfície coletadas no WeatherNext 3 (21 métricas + vento u/v)
VARIAVEIS_WEATHERNEXT_3: tuple[str, ...] = (
    "temperature_2m_mean",
    "temperature_2m_p10",
    "temperature_2m_p50",
    "temperature_2m_p90",
    "dewpoint_temperature_2m_mean",
    "total_precipitation_1hr_mean",
    "total_precipitation_1hr_p10",
    "total_precipitation_1hr_p25",
    "total_precipitation_1hr_p50",
    "total_precipitation_1hr_p75",
    "total_precipitation_1hr_p90",
    "imerg_tp_1hr_mean",
    "imerg_tp_1hr_p50",
    "imerg_tp_1hr_p90",
    "wind_speed_10m_mean",
    "wind_speed_10m_p90",
    "u_component_of_wind_10m_mean",
    "v_component_of_wind_10m_mean",
    "total_cloud_cover_mean",
    "low_cloud_cover_mean",
    "surface_solar_radiation_downwards_1hr_mean",
    "total_sky_direct_solar_radiation_at_surface_1hr_mean",
    "mean_sea_level_pressure_mean",
)


@dataclass(frozen=True)
class DefinicaoModeloOpenMeteo:
    """Especificação de um modelo em `s3://openmeteo/data_run/`."""

    modelo_id: str
    tipo_grade: str  # "regular_wgs84" | "ecmwf_o1280" | "icon_icosaedrica"
    variaveis: tuple[str, ...]
    observacao: str = ""


# Variáveis alvo de superfície (chuva + secagem de rocha + pressão)
_VARS_COMPLETAS_UV = (
    "precipitation",
    "showers",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_u_component_10m",
    "wind_v_component_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "cloud_cover_low",
    "shortwave_radiation",
    "pressure_msl",
)

MODELOS_OPEN_METEO: tuple[DefinicaoModeloOpenMeteo, ...] = (
    DefinicaoModeloOpenMeteo(
        modelo_id="ecmwf_ifs",
        tipo_grade="ecmwf_o1280",
        variaveis=(
            "precipitation",
            "showers",
            "temperature_2m",
            "dew_point_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "wind_gusts_10m",
            "cloud_cover",
            "cloud_cover_low",
            "shortwave_radiation",
            "direct_radiation",
            "pressure_msl",
        ),
        observacao="Grade O1280 Reduced Gaussian (~9 km); usa dew_point_2m nativo",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="ecmwf_ifs025",
        tipo_grade="regular_wgs84",
        variaveis=_VARS_COMPLETAS_UV,
        observacao="Grade regular 0,25° (passo 3 h)",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="ecmwf_aifs025_single",
        tipo_grade="regular_wgs84",
        variaveis=(
            "precipitation",
            "showers",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "cloud_cover",
            "cloud_cover_low",
            "shortwave_radiation",
            "pressure_msl",
        ),
        observacao="Modelo IA ECMWF AIFS 0,25° (passo 6 h)",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="ncep_gfs013",
        tipo_grade="regular_wgs84",
        variaveis=(
            "precipitation",
            "showers",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "cloud_cover",
            "cloud_cover_low",
            "shortwave_radiation",
            "diffuse_radiation",
        ),
        observacao="NOAA GFS 0,125° (passo 1 h)",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="ncep_aigfs025",
        tipo_grade="regular_wgs84",
        variaveis=(
            "precipitation",
            "temperature_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "cloud_cover",
            "cloud_cover_low",
            "pressure_msl",
        ),
        observacao="Modelo IA NOAA AIGFS 0,25°",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="ncep_hgefs025_ensemble_mean",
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
        observacao="Ensemble híbrido NOAA HGEFS 0,25° (média + spread)",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="ukmo_global_deterministic_10km",
        tipo_grade="regular_wgs84",
        variaveis=(
            "precipitation",
            "rain",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_gusts_10m",
            "cloud_cover",
            "cloud_cover_low",
            "shortwave_radiation",
            "direct_radiation",
            "pressure_msl",
        ),
        observacao="UK Met Office Global ~10 km",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="cmc_gem_gdps_15km",
        tipo_grade="regular_wgs84",
        variaveis=(
            "precipitation",
            "showers",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_gusts_10m",
            "cloud_cover",
            "shortwave_radiation",
            "pressure_msl",
        ),
        observacao="CMC GEM GDPS 15 km",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="dwd_icon_global_native",
        tipo_grade="icon_icosaedrica",
        variaveis=(
            "precipitation",
            "rain",
            "showers",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "wind_gusts_10m",
            "cloud_cover",
            "cloud_cover_low",
            "direct_radiation",
            "diffuse_radiation",
            "pressure_msl",
        ),
        observacao="DWD ICON Global malha icosaédrica nativa (~13 km, desde 2026-10-03)",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="dwd_aicon_global_native",
        tipo_grade="icon_icosaedrica",
        variaveis=(
            "precipitation",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "pressure_msl",
        ),
        observacao="Modelo IA DWD AICON malha icosaédrica nativa (desde 2026-10-20)",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="meteofrance_arpege_world025",
        tipo_grade="regular_wgs84",
        variaveis=(
            "precipitation",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "wind_gusts_10m",
            "cloud_cover",
            "cloud_cover_low",
            "shortwave_radiation",
            "pressure_msl",
        ),
        observacao="Météo-France ARPEGE Global 0,25°",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="jma_gsm",
        tipo_grade="regular_wgs84",
        variaveis=(
            "precipitation",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_u_component_10m",
            "wind_v_component_10m",
            "cloud_cover",
            "cloud_cover_low",
            "shortwave_radiation",
            "pressure_msl",
        ),
        observacao="JMA GSM Global",
    ),
    DefinicaoModeloOpenMeteo(
        modelo_id="cma_grapes_global",
        tipo_grade="regular_wgs84",
        variaveis=_VARS_COMPLETAS_UV,
        observacao="CMA GRAPES Global",
    ),
)

MAPA_MODELOS_OPEN_METEO: dict[str, DefinicaoModeloOpenMeteo] = {
    m.modelo_id: m for m in MODELOS_OPEN_METEO
}


def garantir_diretorios_base() -> None:
    """Cria de forma idempotente toda a árvore local em `dados/`."""
    for diretorio in (
        DIR_BRUTOS_INMET,
        DIR_BRUTOS_CEMADEN_MANUAL,
        DIR_BRUTOS_CATALOGOS,
        DIR_BRUTOS_GRADES,
        DIR_PARQUET_MALHA,
        DIR_PARQUET_OBSERVACOES / "inmet",
        DIR_PARQUET_OBSERVACOES / "cemaden",
        DIR_PARQUET_OBSERVACOES / "pardig_nrt",
        DIR_PARQUET_PREVISOES / "open_meteo",
        DIR_PARQUET_PREVISOES / "weathernext_3",
        DIR_PILOTO,
        DIR_ESTADO,
        DIR_RELATORIOS,
    ):
        diretorio.mkdir(parents=True, exist_ok=True)
