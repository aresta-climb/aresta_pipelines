# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Construção unificada da malha espacial do Recorte A (picos + INMET + CEMADEN operantes)."""

from __future__ import annotations

import asyncio
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import polars as pl
from omfiles import OmFileReaderAsync

from aresta_pipelines.coletores.open_meteo_s3 import HttpxRangeFs
from aresta_pipelines.configuracao import (
    DIR_BRUTOS_CATALOGOS,
    DIR_BRUTOS_GRADES,
    DIR_BRUTOS_INMET,
    DIR_PARQUET_MALHA,
    MODELOS_OPEN_METEO,
    URL_CEMADEN_CADASTRO_JSONP,
    URL_INDICE_PICOS,
    URL_INMET_2026_ZIP,
    URL_OPENMETEO_S3,
    DefinicaoModeloOpenMeteo,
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


async def _ler_shape_om_http(url_om: str) -> tuple[int, ...]:
    async with httpx.AsyncClient(timeout=30.0) as cliente:
        fs = HttpxRangeFs(cliente, asyncio.Semaphore(4))
        reader = await OmFileReaderAsync.from_fsspec(fs, url_om)
        try:
            return tuple(int(d) for d in reader.shape)
        finally:
            reader.close()


def _carregar_grade_modelo_open_meteo(
    spec: DefinicaoModeloOpenMeteo,
    cliente: httpx.Client,
    cache_icon: dict[str, GradeIcosaedricaIcon],
    dir_grades: Path,
    url_base_s3: str,
):
    if spec.tipo_grade == "ecmwf_o1280":
        return GradeGaussianaO1280(), True
    if spec.tipo_grade == "icon_icosaedrica":
        if "icon" not in cache_icon:
            cache_icon["icon"] = GradeIcosaedricaIcon(
                caminho_coordinates_om=dir_grades / "dwd_icon_coordinates.om",
                url_base_s3=url_base_s3,
            )
        return cache_icon["icon"], True

    dia_ref = "2026/11/20" if spec.modelo_id == "dwd_icon" else "2026/12/20"
    base = url_base_s3.rstrip("/")
    u = f"{base}/?list-type=2&prefix=data_run/{spec.modelo_id}/{dia_ref}/&delimiter=/"
    root = ET.fromstring(cliente.get(u).text)
    runs = [
        el.text.rstrip("/").split("/")[-1]
        for el in root.findall("s3:CommonPrefixes/s3:Prefix", _NS_S3)
        if el.text
    ]
    if not runs:
        raise RuntimeError(f"Nenhuma rodada encontrada para {spec.modelo_id} em {dia_ref}")
    run = runs[0]
    url_run = f"{base}/data_run/{spec.modelo_id}/{dia_ref}/{run}"
    meta = cliente.get(f"{url_run}/meta.json").json()
    shape = asyncio.run(_ler_shape_om_http(f"{url_run}/{spec.variaveis[0]}.om"))
    return GradeRegularWgs84.a_partir_de_meta_e_shape(meta["crs_wkt"], shape), False


def construir_malha_recorte_a(
    apenas_estacoes_ativas: bool = True,
    modelos: tuple[DefinicaoModeloOpenMeteo, ...] = MODELOS_OPEN_METEO,
    dir_malha: Path = DIR_PARQUET_MALHA,
    dir_grades: Path = DIR_BRUTOS_GRADES,
    caminho_indice_picos: Path | None = None,
    caminho_zip_inmet: Path | None = None,
    caminho_cadastro_cemaden: Path | None = None,
    url_indice_picos: str = URL_INDICE_PICOS,
    url_zip_inmet: str = URL_INMET_2026_ZIP,
    url_cadastro_cemaden: str = URL_CEMADEN_CADASTRO_JSONP,
    url_base_s3: str = URL_OPENMETEO_S3,
) -> dict[str, object]:
    """Constrói e persiste em Parquet (`zstd`) a malha espacial completa do Recorte A."""
    dir_celulas = dir_malha / "celulas_por_modelo"
    dir_celulas.mkdir(parents=True, exist_ok=True)

    df_picos = carregar_picos_publicos(
        caminho_cache=caminho_indice_picos or (DIR_BRUTOS_CATALOGOS / "indice.binarypb"),
        url_indice=url_indice_picos,
    )
    df_inmet = extrair_cadastro_estacoes_inmet(
        caminho_zip=caminho_zip_inmet or (DIR_BRUTOS_INMET / "2026.zip"),
        apenas_ativas=apenas_estacoes_ativas,
        url_zip=url_zip_inmet,
    )
    arq_cem = caminho_cadastro_cemaden or (DIR_BRUTOS_CATALOGOS / "cemaden_311_24.json")
    df_cemaden_full = carregar_estacoes_cemaden(
        caminho_cache=arq_cem,
        apenas_ativas=apenas_estacoes_ativas,
        url_cadastro=url_cadastro_cemaden,
    )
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
    df_pontos.write_parquet(dir_malha / "pontos_recorte_a.parquet", compression="zstd")

    carregar_estacoes_cemaden(
        caminho_cache=arq_cem,
        apenas_ativas=False,
        url_cadastro=url_cadastro_cemaden,
    ).write_parquet(dir_malha / "cadastro_cemaden_completo.parquet", compression="zstd")

    pontos_iter = list(
        zip(
            df_pontos["ponto_id"].to_list(),
            df_pontos["latitude"].to_list(),
            df_pontos["longitude"].to_list(),
            strict=True,
        )
    )

    cliente = httpx.Client(timeout=30.0, transport=httpx.HTTPTransport(retries=3))
    cache_icon: dict[str, GradeIcosaedricaIcon] = {}
    pontes: list[pl.DataFrame] = []
    resumo_modelos: dict[str, int] = {}

    try:
        # 1. WeatherNext 3 / PARDIG (grade 0,10°)
        grade_wn = GradeWeatherNext0p1()
        mapeados_wn = [grade_wn.mapear(lat, lon) for _, lat, lon in pontos_iter]
        pontes.append(
            pl.DataFrame(
                {
                    "modelo_id": ["weathernext_3"] * len(pontos_iter),
                    "ponto_id": [pid for pid, _, _ in pontos_iter],
                    "celula_id": [m.celula_id for m in mapeados_wn],
                    "idx_y": [m.idx_y for m in mapeados_wn],
                    "idx_x": [m.idx_x for m in mapeados_wn],
                    "distancia_km": [m.distancia_km for m in mapeados_wn],
                }
            )
        )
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

        # 2. Modelos globais atmosféricos Open-Meteo
        for spec in modelos:
            grade, eh_1d = _carregar_grade_modelo_open_meteo(
                spec=spec,
                cliente=cliente,
                cache_icon=cache_icon,
                dir_grades=dir_grades,
                url_base_s3=url_base_s3,
            )
            mapeados = [grade.mapear(lat, lon) for _, lat, lon in pontos_iter]
            pontes.append(
                pl.DataFrame(
                    {
                        "modelo_id": [spec.modelo_id] * len(pontos_iter),
                        "ponto_id": [pid for pid, _, _ in pontos_iter],
                        "celula_id": [m.celula_id for m in mapeados],
                        "idx_y": [m.idx_y for m in mapeados],
                        "idx_x": [m.idx_x for m in mapeados],
                        "distancia_km": [m.distancia_km for m in mapeados],
                    }
                )
            )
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
                dir_grades=dir_grades,
                url_base_s3=url_base_s3,
            )
            df_cel = df_cel.with_columns(pl.Series("altitude_modelo_m", altitudes, dtype=pl.Float64))
            df_cel.write_parquet(dir_celulas / f"{spec.modelo_id}.parquet", compression="zstd")
            resumo_modelos[spec.modelo_id] = df_cel.height
    finally:
        cliente.close()

    pl.concat(pontes, how="vertical").write_parquet(
        dir_malha / "ponte_ponto_celula.parquet",
        compression="zstd",
    )

    return {
        "total_pontos": df_pontos.height,
        "total_picos": df_picos.height,
        "total_inmet": df_inmet.height,
        "total_cemaden": df_cemaden.height,
        "celulas_por_modelo": resumo_modelos,
    }
