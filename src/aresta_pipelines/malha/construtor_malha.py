# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Construção unificada da malha espacial do Recorte A (picos + INMET + CEMADEN)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx
import polars as pl
import s3fs
from omfiles import OmFileReader

from aresta_pipelines.configuracao import (
    DIR_PARQUET_MALHA,
    MODELOS_OPEN_METEO,
    URL_OPENMETEO_S3,
    garantir_diretorios_base,
)
from aresta_pipelines.malha.cadastro_cemaden import carregar_estacoes_cemaden
from aresta_pipelines.malha.cadastro_inmet import extrair_cadastro_estacoes_inmet
from aresta_pipelines.malha.cadastro_picos import carregar_picos_publicos
from aresta_pipelines.malha.grades_nativas import (
    GradeGaussianaO1280,
    GradeIcosaedricaIcon,
    GradeRegularWgs84,
    GradeWeatherNext0p1,
    ler_altitudes_hsurf,
)

_NS_S3 = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def classificar_regiao_escalada(uf: str, lat: float, lon: float) -> str:
    """Classifica um ponto nos biomas/regiões estratégicas de avaliação do Aresta Climb."""
    uf_u = (uf or "").strip().upper()
    if uf_u == "MG":
        if -21.2 <= lat <= -18.5 and -45.5 <= lon <= -42.5:
            return "MG Central"
        return "MG Outros / Mantiqueira"
    if uf_u in ("SP", "RJ") and lon >= -48.5 and lat <= -21.5:
        return "Serra do Mar SP/RJ"
    if uf_u in ("SP", "RJ", "ES"):
        return "Sudeste Litoral/Interior"
    if uf_u in ("PR", "SC", "RS"):
        return "Sul"
    if uf_u == "BA" and -14.2 <= lat <= -10.8 and -42.5 <= lon <= -40.5:
        return "Chapada Diamantina/BA"
    if uf_u in ("BA", "SE", "AL", "PE", "PB", "RN", "CE", "PI", "MA"):
        return "Nordeste"
    if uf_u in ("DF", "GO", "MT", "MS"):
        return "Centro-Oeste"
    if uf_u in ("AM", "PA", "AC", "RO", "RR", "AP", "TO"):
        return "Norte"
    return "Outros"


def _carregar_grade_modelo_open_meteo(
    modelo_id: str,
    tipo_grade: str,
    cliente: httpx.Client,
    fs: s3fs.S3FileSystem,
    cache_icon: dict[str, GradeIcosaedricaIcon],
):
    if tipo_grade == "ecmwf_o1280":
        return GradeGaussianaO1280(), True
    if tipo_grade == "icon_icosaedrica":
        if "icon" not in cache_icon:
            cache_icon["icon"] = GradeIcosaedricaIcon()
        return cache_icon["icon"], True

    # Grade regular WGS 84: lê BBOX + shape de uma rodada de referência
    dia_ref = "2026/11/20" if modelo_id == "dwd_icon" else "2026/12/20"
    u = f"{URL_OPENMETEO_S3}/?list-type=2&prefix=data_run/{modelo_id}/{dia_ref}/&delimiter=/"
    root = ET.fromstring(cliente.get(u).text)
    runs = [el.text.rstrip("/").split("/")[-1] for el in root.findall("s3:CommonPrefixes/s3:Prefix", _NS_S3)]
    if not runs:
        raise RuntimeError(f"Nenhuma rodada encontrada para {modelo_id} em {dia_ref}")
    run = runs[0]
    meta = cliente.get(f"{URL_OPENMETEO_S3}/data_run/{modelo_id}/{dia_ref}/{run}/meta.json").json()
    with OmFileReader.from_fsspec(fs, f"openmeteo/data_run/{modelo_id}/{dia_ref}/{run}/precipitation.om") as r:
        shape = r.shape
    return GradeRegularWgs84.a_partir_de_meta_e_shape(meta["crs_wkt"], shape), False


def construir_malha_recorte_a(incluir_cemaden_inativas: bool = False) -> dict[str, object]:
    """Constrói e persiste em Parquet (`zstd`) a malha espacial completa do Recorte A.

    Gera:
      - `dados/parquet/malha/pontos_recorte_a.parquet`
      - `dados/parquet/malha/celulas_por_modelo/{modelo_id}.parquet`
      - `dados/parquet/malha/ponte_ponto_celula.parquet`
    """
    garantir_diretorios_base()
    dir_celulas = DIR_PARQUET_MALHA / "celulas_por_modelo"
    dir_celulas.mkdir(parents=True, exist_ok=True)

    df_picos = carregar_picos_publicos()
    df_inmet = extrair_cadastro_estacoes_inmet()
    df_cemaden_full = carregar_estacoes_cemaden(apenas_ativas=not incluir_cemaden_inativas)
    df_cemaden = df_cemaden_full.select(df_picos.columns)

    df_pontos = pl.concat([df_picos, df_inmet, df_cemaden], how="vertical")
    df_pontos = df_pontos.with_columns(
        pl.struct(["uf", "latitude", "longitude"])
        .map_elements(
            lambda s: classificar_regiao_escalada(s["uf"], s["latitude"], s["longitude"]),
            return_dtype=pl.String,
        )
        .alias("regiao_escalada")
    )
    df_pontos.write_parquet(DIR_PARQUET_MALHA / "pontos_recorte_a.parquet", compression="zstd")

    # Também guarda o cadastro completo do CEMADEN (ativas + inativas) para o ingestor manual
    carregar_estacoes_cemaden(apenas_ativas=False).write_parquet(
        DIR_PARQUET_MALHA / "cadastro_cemaden_completo.parquet",
        compression="zstd",
    )

    pontos_iter = list(
        zip(
            df_pontos["ponto_id"].to_list(),
            df_pontos["latitude"].to_list(),
            df_pontos["longitude"].to_list(),
            strict=True,
        )
    )

    cliente = httpx.Client(timeout=30.0, transport=httpx.HTTPTransport(retries=3))
    fs = s3fs.S3FileSystem(anon=True)
    cache_icon: dict[str, GradeIcosaedricaIcon] = {}
    pontes: list[pl.DataFrame] = []
    resumo_modelos: dict[str, int] = {}

    # 1. WeatherNext 3 / PARDIG (grade 0,10°)
    grade_wn = GradeWeatherNext0p1()
    mapeados_wn = [grade_wn.mapear(lat, lon) for _, lat, lon in pontos_iter]
    df_ponte_wn = pl.DataFrame(
        {
            "modelo_id": ["weathernext_3"] * len(pontos_iter),
            "ponto_id": [pid for pid, _, _ in pontos_iter],
            "celula_id": [m.celula_id for m in mapeados_wn],
            "idx_y": [m.idx_y for m in mapeados_wn],
            "idx_x": [m.idx_x for m in mapeados_wn],
            "distancia_km": [m.distancia_km for m in mapeados_wn],
        }
    )
    pontes.append(df_ponte_wn)
    df_cel_wn = (
        pl.DataFrame(
            {
                "celula_id": [m.celula_id for m in mapeados_wn],
                "idx_y": [m.idx_y for m in mapeados_wn],
                "idx_x": [m.idx_x for m in mapeados_wn],
                "lat_celula": [m.lat_celula for m in mapeados_wn],
                "lon_celula": [m.lon_celula for m in mapeados_wn],
            }
        )
        .unique(subset=["idx_y", "idx_x"])
        .sort(["idx_y", "idx_x"])
        .with_columns(pl.lit(None, dtype=pl.Float64).alias("altitude_modelo_m"))
    )
    df_cel_wn.write_parquet(dir_celulas / "weathernext_3.parquet", compression="zstd")
    resumo_modelos["weathernext_3"] = df_cel_wn.height

    # 2. Todos os 13 modelos Open-Meteo (regulares + O1280 + ICON icosaédrico)
    for spec in MODELOS_OPEN_METEO:
        grade, eh_1d = _carregar_grade_modelo_open_meteo(
            spec.modelo_id, spec.tipo_grade, cliente, fs, cache_icon
        )
        mapeados = [grade.mapear(lat, lon) for _, lat, lon in pontos_iter]
        df_ponte = pl.DataFrame(
            {
                "modelo_id": [spec.modelo_id] * len(pontos_iter),
                "ponto_id": [pid for pid, _, _ in pontos_iter],
                "celula_id": [m.celula_id for m in mapeados],
                "idx_y": [m.idx_y for m in mapeados],
                "idx_x": [m.idx_x for m in mapeados],
                "distancia_km": [m.distancia_km for m in mapeados],
            }
        )
        pontes.append(df_ponte)
        df_cel = (
            pl.DataFrame(
                {
                    "celula_id": [m.celula_id for m in mapeados],
                    "idx_y": [m.idx_y for m in mapeados],
                    "idx_x": [m.idx_x for m in mapeados],
                    "lat_celula": [m.lat_celula for m in mapeados],
                    "lon_celula": [m.lon_celula for m in mapeados],
                }
            )
            .unique(subset=["idx_y", "idx_x"])
            .sort(["idx_y", "idx_x"])
        )
        altitudes = ler_altitudes_hsurf(
            spec.modelo_id,
            df_cel["idx_y"].to_list(),
            df_cel["idx_x"].to_list(),
            grade_1d=eh_1d,
        )
        df_cel = df_cel.with_columns(pl.Series("altitude_modelo_m", altitudes, dtype=pl.Float64))
        df_cel.write_parquet(dir_celulas / f"{spec.modelo_id}.parquet", compression="zstd")
        resumo_modelos[spec.modelo_id] = df_cel.height

    pl.concat(pontes, how="vertical").write_parquet(
        DIR_PARQUET_MALHA / "ponte_ponto_celula.parquet",
        compression="zstd",
    )

    return {
        "total_pontos": df_pontos.height,
        "total_picos": df_picos.height,
        "total_inmet": df_inmet.height,
        "total_inmet_ativas_recorte": int(df_inmet.filter(pl.col("ativo")).height),
        "total_cemaden_malha": df_cemaden.height,
        "celulas_por_modelo": resumo_modelos,
    }
