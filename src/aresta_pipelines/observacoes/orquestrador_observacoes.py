# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Orquestrador ponta a ponta do Golden Set Observacional v2 (`MLP Residual Multi-Head ONNX`).

Executa de forma idempotente e atômica:
1. QC simétrico de pluviômetros (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`);
2. QC independente das 8 variáveis de secagem do INMET (`inmet_limpo_v1/secagem_horario.parquet`);
3. Máscara de integridade explícita do `google_pardig` (quadros `404` nunca viram `0,0 mm`);
4. Agregação horária geodésica do `NOAA GOES-19 GLM` para TODOS os alvos públicos (`INMET`,
   `CEMADEN` e `32` picos públicos, excluindo estritamente `residencia_camera`);
5. Painel `6 h` com preservação de `NaN` autêntico em blocos incompletos e lags contíguos `t - 6 h`
   calculados sobre a grade temporal completa antes do join com estações;
6. Calibração regional `Quantile Mapping` 5-Fold (`inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`);
7. Fusão areal unificada v2 (`combinado_areal_0p10_v2`) via `MLP Residual Multi-Head ONNX`
   (único artefato `.onnx`, zero `XGBoost`, zero `PyTorch` em runtime);
8. Camada pontual `combinado_hibrido_v2` via `Residual Kriging/IDW` (*leave-station-out* nas
   estações + projeção nos `32` picos públicos);
9. Cópia automática das Fichas Técnicas co-locadas e do guia arquitetural ONNX para `dados/` e `modelos/`.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from aresta_pipelines.observacoes.alinhamento_temporal import (
    construir_mascara_integridade_pardig,
    escrever_parquet_atomico,
    sql_hora_canonica_utc,
)
from aresta_pipelines.observacoes.calibracao_satelites import (
    calibrar_serie_5fold_espacial,
    salvar_artefato_qm_json,
)
from aresta_pipelines.observacoes.combinado_hibrido import construir_combinado_hibrido_v1
from aresta_pipelines.observacoes.fusao_areal_5fold import (
    prever_fusao_operacional_onnx,
    treinar_fusao_areal_v2_5fold,
)
from aresta_pipelines.observacoes.golden_label_glm import (
    construir_raios_glm_horario_v1,
    derivar_rotulos_tempestade,
)
from aresta_pipelines.observacoes.qc_pluviometros import executar_qc_pluviometros_em_disco
from aresta_pipelines.observacoes.qc_secagem_inmet import aplicar_qc_secagem_inmet

PASTA_FICHAS_COLOCADAS = Path(__file__).resolve().parent
GUIA_ARQUITETURA_ONNX = PASTA_FICHAS_COLOCADAS.parent / "modelos_onnx" / "arquitetura_mlp_multihead_onnx.md"

FICHAS_DATASETS: tuple[str, ...] = (
    "inmet_limpo_v1",
    "cemaden_limpo_v1",
    "combinado_pontual_v1",
    "inpe_merge_calibrado_v1",
    "pardig_nrt_calibrado_v1",
    "combinado_areal_0p10_v2",
    "combinado_hibrido_v2",
    "raios_glm_horario_v1",
)

FICHAS_MODELOS: tuple[str, ...] = ("mlp_residual_onnx_v2",)


@dataclass(frozen=True)
class ConfiguracaoGoldenSet:
    """Parâmetros explícitos de entrada/saída para a construção idempotente do Golden Set v2."""

    dir_observacoes: Path
    caminho_pontos: Path
    dir_saida_datasets: Path
    dir_saida_modelos: Path
    inicio_utc: datetime
    fim_utc: datetime
    n_splits: int = 5
    dim_oculta_onnx: int = 128
    epocas_onnx: int = 20
    embargo_dias: int = 2


def _coletar_alvos_publicos_glm(
    pontos_publicos: pl.DataFrame,
    combinado_6h: pl.DataFrame,
) -> pl.DataFrame:
    """Reúne todos os alvos públicos (`pico`, `inmet`, `cemaden`), excluindo `residencia_camera`."""
    base_pts = pontos_publicos.select(["ponto_id", "latitude", "longitude"])
    est_limpas = (
        combinado_6h.select(["estacao_id", "latitude", "longitude"])
        .unique(subset=["estacao_id"])
        .rename({"estacao_id": "ponto_id"})
    )
    return pl.concat([base_pts, est_limpas], how="vertical").unique(subset=["ponto_id"]).sort("ponto_id")


def _montar_painel_6h_estacoes_e_picos(
    cfg: ConfiguracaoGoldenSet,
    combinado_6h: pl.DataFrame,
    picos_df: pl.DataFrame,
    glm_6h: pl.DataFrame,
    mascara_pardig: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Alinha MERGE, PARDIG, IMERG e GLM em grade contígua `6 h` preservando `NaN` e lags exatos `t - 6 h`."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    base_obs = str(cfg.dir_observacoes).replace("\\", "/")
    ini_utc = cfg.inicio_utc.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    fim_utc = cfg.fim_utc.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    ini_s = ini_utc.replace(tzinfo=None).isoformat(sep=" ")
    fim_s = fim_utc.replace(tzinfo=None).isoformat(sep=" ")

    est_unicas = (
        combinado_6h.select(["estacao_id", "uf", "latitude", "longitude"])
        .unique(subset=["estacao_id"])
        .rename({"estacao_id": "alvo_id"})
    )
    picos_meta = picos_df.select(["ponto_id", "uf", "latitude", "longitude"]).rename({"ponto_id": "alvo_id"})
    alvos_meta = pl.concat([est_unicas, picos_meta], how="vertical").unique(subset=["alvo_id"])
    con.register("alvos_meta_df", alvos_meta)

    con.execute(
        """
        CREATE TABLE alvos_grade AS
        SELECT
            alvo_id,
            uf,
            latitude,
            longitude,
            CAST(ROUND((latitude + 90.0) * 10.0) AS INTEGER) AS idx_lat_p,
            CAST(ROUND(((longitude + 360.0) % 360.0) * 10.0) AS INTEGER) AS idx_lon_p,
            CAST(FLOOR(latitude * 10.0) AS INTEGER) AS cell_lat,
            CAST(FLOOR(longitude * 10.0) AS INTEGER) AS cell_lon
        FROM alvos_meta_df
        """
    )

    expr_merge = sql_hora_canonica_utc("inpe_merge", "m.hora_fim_utc")
    expr_pardig = sql_hora_canonica_utc("pardig_nrt", "p.quadro_utc")
    expr_imerg = sql_hora_canonica_utc("nasa_imerg_late", "i.quadro_utc")

    sat_6h = con.sql(
        f"""
        WITH merge_6h AS (
            SELECT
                a.alvo_id,
                DATE_TRUNC('day', {expr_merge}) + INTERVAL (CAST(EXTRACT(HOUR FROM {expr_merge}) AS INTEGER) // 6 * 6) HOUR AS bloco_naive,
                SUM(m.chuva_mm) AS merge_mm
            FROM read_parquet('{base_obs}/inpe_merge/**/dados.parquet', hive_partitioning=true) m
            JOIN alvos_grade a
              ON CAST(ROUND(m.latitude * 10.0 - 0.5) AS INTEGER) = a.cell_lat
             AND CAST(ROUND(m.longitude * 10.0 - 0.5) AS INTEGER) = a.cell_lon
            WHERE {expr_merge} >= TIMESTAMP '{ini_s}' AND {expr_merge} < TIMESTAMP '{fim_s}'
            GROUP BY 1, 2
        ),
        pardig_6h AS (
            SELECT
                a.alvo_id,
                DATE_TRUNC('day', {expr_pardig}) + INTERVAL (CAST(EXTRACT(HOUR FROM {expr_pardig}) AS INTEGER) // 6 * 6) HOUR AS bloco_naive,
                SUM(p.chuva_mm) AS pardig_mm
            FROM read_parquet('{base_obs}/pardig_nrt/**/dados.parquet', hive_partitioning=true) p
            JOIN alvos_grade a
              ON CAST(p.idx_lat AS INTEGER) = a.idx_lat_p
             AND CAST(p.idx_lon AS INTEGER) = a.idx_lon_p
            WHERE {expr_pardig} >= TIMESTAMP '{ini_s}' AND {expr_pardig} < TIMESTAMP '{fim_s}'
            GROUP BY 1, 2
        ),
        imerg_6h AS (
            SELECT
                a.alvo_id,
                DATE_TRUNC('day', {expr_imerg}) + INTERVAL (CAST(EXTRACT(HOUR FROM {expr_imerg}) AS INTEGER) // 6 * 6) HOUR AS bloco_naive,
                SUM(i.chuva_mm) AS imerg_mm,
                AVG(i.qualidade_imerg) AS imerg_qualidade
            FROM read_parquet('{base_obs}/nasa_imerg_late/**/dados.parquet', hive_partitioning=true) i
            JOIN alvos_grade a
              ON CAST(ROUND(i.latitude * 10.0 - 0.5) AS INTEGER) = a.cell_lat
             AND CAST(ROUND(i.longitude * 10.0 - 0.5) AS INTEGER) = a.cell_lon
            WHERE {expr_imerg} >= TIMESTAMP '{ini_s}' AND {expr_imerg} < TIMESTAMP '{fim_s}'
            GROUP BY 1, 2
        )
        SELECT
            COALESCE(m.alvo_id, p.alvo_id, i.alvo_id) AS alvo_id,
            COALESCE(m.bloco_naive, p.bloco_naive, i.bloco_naive) AS bloco_naive,
            m.merge_mm,
            p.pardig_mm,
            i.imerg_mm,
            i.imerg_qualidade
        FROM merge_6h m
        FULL OUTER JOIN pardig_6h p USING (alvo_id, bloco_naive)
        FULL OUTER JOIN imerg_6h i USING (alvo_id, bloco_naive)
        """
    ).pl()
    sat_6h = sat_6h.with_columns(
        pl.col("bloco_naive").dt.replace_time_zone("UTC").alias("bloco_6h_utc")
    ).drop("bloco_naive")

    # Integridade temporal real por bloco 6 h: blocos incompletos viram null (NaN), nunca 0,0
    merge_int = con.sql(
        f"""
        SELECT
            DATE_TRUNC('day', {expr_merge}) + INTERVAL (CAST(EXTRACT(HOUR FROM {expr_merge}) AS INTEGER) // 6 * 6) HOUR AS bloco_naive,
            COUNT(DISTINCT {expr_merge}) = 6 AS merge_bloco_integro
        FROM read_parquet('{base_obs}/inpe_merge/**/dados.parquet', hive_partitioning=true) m
        WHERE {expr_merge} >= TIMESTAMP '{ini_s}' AND {expr_merge} < TIMESTAMP '{fim_s}'
        GROUP BY 1
        """
    ).pl()
    merge_int = merge_int.with_columns(
        pl.col("bloco_naive").dt.replace_time_zone("UTC").alias("bloco_6h_utc")
    ).drop("bloco_naive")

    pardig_int = (
        mascara_pardig.with_columns(
            pl.col("hora_utc").dt.convert_time_zone("UTC").dt.truncate("6h").alias("bloco_6h_utc")
        )
        .group_by("bloco_6h_utc")
        .agg((pl.col("hora_integra").sum() == 6).alias("pardig_bloco_integro"))
    )

    glm_ref = glm_6h.select(
        [
            pl.col("ponto_id").alias("alvo_id"),
            pl.col("bloco_utc").alias("bloco_6h_utc"),
            pl.col("flashes_25km").cast(pl.Float64).alias("glm_flashes_25km"),
        ]
    )

    n_blocos = int((fim_utc - ini_utc).total_seconds() // (6 * 3600))
    blocos_grade = pl.DataFrame(
        {"bloco_6h_utc": [ini_utc + timedelta(hours=6 * i) for i in range(n_blocos)]}
    )

    # Lags contíguos t - 6 h calculados sobre a grade completa ANTES do join com as estações
    grade_lags = (
        alvos_meta.select(["alvo_id"])
        .join(blocos_grade, how="cross")
        .join(sat_6h, on=["alvo_id", "bloco_6h_utc"], how="left")
        .join(glm_ref, on=["alvo_id", "bloco_6h_utc"], how="left")
        .join(merge_int, on="bloco_6h_utc", how="left")
        .join(pardig_int, on="bloco_6h_utc", how="left")
        .with_columns(
            pl.when(pl.col("merge_bloco_integro").fill_null(False))
            .then(pl.col("merge_mm").fill_null(0.0))
            .otherwise(None)
            .alias("merge_mm"),
            pl.when(pl.col("pardig_bloco_integro").fill_null(False))
            .then(pl.col("pardig_mm").fill_null(0.0))
            .otherwise(None)
            .alias("pardig_mm"),
            pl.col("imerg_mm").fill_null(0.0).alias("imerg_mm"),
            pl.col("imerg_qualidade").fill_null(0.0).alias("imerg_qualidade"),
            pl.col("glm_flashes_25km").alias("glm_flashes_25km"),
            pl.col("bloco_6h_utc").dt.hour().cast(pl.Int32).alias("hora_utc_int"),
        )
        .drop(["merge_bloco_integro", "pardig_bloco_integro"])
        .sort(["alvo_id", "bloco_6h_utc"])
        .with_columns(
            pl.col("merge_mm").shift(1).over("alvo_id").alias("merge_lag1_mm"),
            pl.col("pardig_mm").shift(1).over("alvo_id").alias("pardig_lag1_mm"),
            pl.col("imerg_mm").shift(1).over("alvo_id").alias("imerg_lag1_mm"),
            pl.col("glm_flashes_25km").shift(1).over("alvo_id").alias("glm_lag1_25km"),
        )
    )

    base_est = combinado_6h.rename({"estacao_id": "alvo_id", "chuva_mm": "chuva_obs_mm"})
    base_picos = picos_meta.join(blocos_grade, how="cross")
    painel_est = base_est.join(grade_lags, on=["alvo_id", "bloco_6h_utc"], how="left")
    painel_picos = base_picos.join(grade_lags, on=["alvo_id", "bloco_6h_utc"], how="left")
    return painel_est, painel_picos


def _executar_qc_secagem_inmet_em_disco(cfg: ConfiguracaoGoldenSet) -> int:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    base_obs = str(cfg.dir_observacoes).replace("\\", "/")
    arq_pts = str(cfg.caminho_pontos).replace("\\", "/")
    ini_s = cfg.inicio_utc.astimezone(UTC).replace(tzinfo=None).isoformat(sep=" ")
    fim_s = cfg.fim_utc.astimezone(UTC).replace(tzinfo=None).isoformat(sep=" ")
    expr_acum = sql_hora_canonica_utc("inmet", "timestamp_utc")

    df_in = con.sql(
        f"""
        WITH base AS (
            SELECT
                codigo_inmet,
                DATE_TRUNC('hour', (timestamp_utc AT TIME ZONE 'UTC')) AS hora_inst_naive,
                {expr_acum} AS hora_acum_naive,
                chuva_mm,
                temp_c,
                ponto_orvalho_c,
                umidade_rel_pct,
                vento_vel_ms,
                vento_rajada_ms,
                vento_dir_graus,
                radiacao_global_wm2,
                pressao_estacao_hpa
            FROM read_parquet('{base_obs}/inmet/**/dados.parquet', hive_partitioning=true)
        ),
        inst AS (
            SELECT
                codigo_inmet,
                hora_inst_naive AS hora_naive,
                temp_c,
                ponto_orvalho_c,
                umidade_rel_pct,
                vento_vel_ms,
                vento_rajada_ms,
                vento_dir_graus,
                pressao_estacao_hpa
            FROM base
            WHERE hora_inst_naive >= TIMESTAMP '{ini_s}' AND hora_inst_naive < TIMESTAMP '{fim_s}'
        ),
        acum AS (
            SELECT
                codigo_inmet,
                hora_acum_naive AS hora_naive,
                chuva_mm,
                radiacao_global_wm2
            FROM base
            WHERE hora_acum_naive >= TIMESTAMP '{ini_s}' AND hora_acum_naive < TIMESTAMP '{fim_s}'
        )
        SELECT
            COALESCE(i.codigo_inmet, a.codigo_inmet) AS codigo_inmet,
            COALESCE(i.hora_naive, a.hora_naive) AS hora_naive,
            p.altitude_m,
            a.chuva_mm,
            i.temp_c,
            i.ponto_orvalho_c,
            i.umidade_rel_pct,
            i.vento_vel_ms,
            i.vento_rajada_ms,
            i.vento_dir_graus,
            a.radiacao_global_wm2,
            i.pressao_estacao_hpa
        FROM inst i
        FULL OUTER JOIN acum a
          ON a.codigo_inmet = i.codigo_inmet AND a.hora_naive = i.hora_naive
        LEFT JOIN read_parquet('{arq_pts}') p
          ON p.origem = 'inmet' AND p.codigo_origem = COALESCE(i.codigo_inmet, a.codigo_inmet)
        """
    ).pl()
    df_in = df_in.with_columns(pl.col("hora_naive").dt.replace_time_zone("UTC").alias("hora_utc")).drop(
        "hora_naive"
    )
    secagem_limpa = aplicar_qc_secagem_inmet(df_in)
    escrever_parquet_atomico(secagem_limpa, cfg.dir_saida_datasets / "inmet_limpo_v1" / "secagem_horario.parquet")
    return secagem_limpa.height


def _copiar_fichas_para_saidas(cfg: ConfiguracaoGoldenSet) -> None:
    for nome_ds in FICHAS_DATASETS:
        origem = PASTA_FICHAS_COLOCADAS / f"{nome_ds}.md"
        destino = cfg.dir_saida_datasets / nome_ds / "FICHA_TECNICA.md"
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origem, destino)

    cfg.dir_saida_modelos.mkdir(parents=True, exist_ok=True)
    for nome_mod in FICHAS_MODELOS:
        shutil.copy2(PASTA_FICHAS_COLOCADAS / f"{nome_mod}.md", cfg.dir_saida_modelos / f"{nome_mod}.md")
    shutil.copy2(GUIA_ARQUITETURA_ONNX, cfg.dir_saida_modelos / GUIA_ARQUITETURA_ONNX.name)


def construir_golden_set_v2(cfg: ConfiguracaoGoldenSet) -> dict[str, Any]:
    """Executa integralmente o Golden Set Observacional v2 com `MLP Residual Multi-Head ONNX`."""
    # 1. QC Pluviômetros (INMET, CEMADEN e Combinado Pontual)
    resumo_qc = executar_qc_pluviometros_em_disco(
        dir_observacoes=cfg.dir_observacoes,
        caminho_pontos=cfg.caminho_pontos,
        dir_saida=cfg.dir_saida_datasets,
        inicio_utc=cfg.inicio_utc,
        fim_utc=cfg.fim_utc,
    )

    # 2. QC independente das 8 variáveis de secagem do INMET
    linhas_secagem = _executar_qc_secagem_inmet_em_disco(cfg)

    # 3. Máscara explícita de lacunas (404) do PARDIG-NRT
    mascara_pardig = construir_mascara_integridade_pardig(
        glob_parquets=str(cfg.dir_observacoes / "pardig_nrt" / "**" / "quadros.parquet"),
        inicio_utc=cfg.inicio_utc,
        fim_utc=cfg.fim_utc,
    )
    escrever_parquet_atomico(
        mascara_pardig,
        cfg.dir_saida_datasets / "google_pardig" / "mascara_integridade_horaria.parquet",
    )

    # 4. Golden Label GOES-19 GLM para TODOS os alvos públicos (INMET + CEMADEN + picos, zero privados)
    combinado_6h = pl.read_parquet(cfg.dir_saida_datasets / "combinado_pontual_v1" / "chuva_6h.parquet")
    pontos_publicos = pl.read_parquet(cfg.caminho_pontos).filter(
        pl.col("origem").is_in(["pico", "inmet", "cemaden"])
    )
    alvos_glm = _coletar_alvos_publicos_glm(pontos_publicos, combinado_6h)
    glm_h = construir_raios_glm_horario_v1(
        glob_flashes=str(cfg.dir_observacoes / "goes19_glm" / "**" / "flashes.parquet"),
        pontos=alvos_glm,
        inicio_utc=cfg.inicio_utc,
        fim_utc=cfg.fim_utc,
        destino_parquet=cfg.dir_saida_datasets / "raios_glm_horario_v1" / "raios_horario.parquet",
    )
    glm_3h = derivar_rotulos_tempestade(glm_h, janela_h=3)
    glm_6h = derivar_rotulos_tempestade(glm_h, janela_h=6)
    escrever_parquet_atomico(glm_3h, cfg.dir_saida_datasets / "raios_glm_horario_v1" / "rotulos_3h.parquet")
    escrever_parquet_atomico(glm_6h, cfg.dir_saida_datasets / "raios_glm_horario_v1" / "rotulos_6h.parquet")

    # 5. Painel 6 h contíguo (NaN autêntico + lags exatos t - 6 h) e QM Regional individual
    picos_df = pontos_publicos.filter(pl.col("origem") == "pico")
    painel_est_6h, painel_picos_6h = _montar_painel_6h_estacoes_e_picos(
        cfg, combinado_6h, picos_df, glm_6h, mascara_pardig
    )

    merge_cal_df, qm_merge = calibrar_serie_5fold_espacial(
        painel_est_6h.filter(pl.col("merge_mm").is_not_null()),
        coluna_entrada="merge_mm",
        coluna_alvo="chuva_obs_mm",
        n_splits=cfg.n_splits,
    )
    pardig_cal_df, qm_pardig = calibrar_serie_5fold_espacial(
        painel_est_6h.filter(pl.col("pardig_mm").is_not_null()),
        coluna_entrada="pardig_mm",
        coluna_alvo="chuva_obs_mm",
        n_splits=cfg.n_splits,
    )
    escrever_parquet_atomico(merge_cal_df, cfg.dir_saida_datasets / "inpe_merge_calibrado_v1" / "chuva_6h.parquet")
    escrever_parquet_atomico(pardig_cal_df, cfg.dir_saida_datasets / "pardig_nrt_calibrado_v1" / "chuva_6h.parquet")
    salvar_artefato_qm_json(qm_merge, cfg.dir_saida_modelos / "inpe_merge_qm_regional.json")
    salvar_artefato_qm_json(qm_pardig, cfg.dir_saida_modelos / "pardig_nrt_qm_regional.json")

    # 6. Fusão Areal Unificada v2 (`MLP Residual Multi-Head ONNX`, zero XGBoost)
    res_fusao = treinar_fusao_areal_v2_5fold(
        painel_est_6h,
        dir_modelos=cfg.dir_saida_modelos,
        n_splits=cfg.n_splits,
        dim_oculta=cfg.dim_oculta_onnx,
        epocas=cfg.epocas_onnx,
        embargo_dias=cfg.embargo_dias,
    )
    oof_areal = res_fusao["oof_completo"]
    escrever_parquet_atomico(oof_areal, cfg.dir_saida_datasets / "combinado_areal_0p10_v2" / "chuva_6h_oof.parquet")
    escrever_parquet_atomico(
        res_fusao["oof_sem_merge"],
        cfg.dir_saida_datasets / "combinado_areal_0p10_v2" / "chuva_6h_oof_sem_merge.parquet",
    )

    # 7. Camada Pontual `combinado_hibrido_v2` (leave-station-out + 32 picos via ONNX CPU)
    vizinhos_6h = oof_areal.select(
        [
            pl.col("alvo_id").alias("estacao_id"),
            pl.col("latitude"),
            pl.col("longitude"),
            pl.col("bloco_6h_utc").alias("instante_utc"),
            pl.col("chuva_obs_mm"),
            pl.col("chuva_mm").alias("chuva_areal_mm"),
            pl.col("prob_chuva_0p2mm").alias("prob_areal_0p2mm"),
            pl.col("prob_chuva_2mm").alias("prob_areal_2mm"),
            pl.col("prob_chuva_10mm").alias("prob_areal_10mm"),
        ]
    )
    alvos_est = vizinhos_6h.rename({"estacao_id": "alvo_id"}).drop("chuva_obs_mm")
    hibrido_est = construir_combinado_hibrido_v1(alvos_est, vizinhos_6h, excluir_propria_estacao=True)
    escrever_parquet_atomico(
        hibrido_est,
        cfg.dir_saida_datasets / "combinado_hibrido_v2" / "estacoes_leave_out_6h.parquet",
    )

    areal_picos = prever_fusao_operacional_onnx(
        painel_picos_6h,
        caminho_onnx=Path(res_fusao["caminho_onnx"]),
    )
    escrever_parquet_atomico(areal_picos, cfg.dir_saida_datasets / "combinado_areal_0p10_v2" / "picos_6h.parquet")

    alvos_picos = areal_picos.select(
        [
            pl.col("alvo_id"),
            pl.col("latitude"),
            pl.col("longitude"),
            pl.col("bloco_6h_utc").alias("instante_utc"),
            pl.col("chuva_mm").alias("chuva_areal_mm"),
            pl.col("prob_chuva_0p2mm").alias("prob_areal_0p2mm"),
            pl.col("prob_chuva_2mm").alias("prob_areal_2mm"),
            pl.col("prob_chuva_10mm").alias("prob_areal_10mm"),
        ]
    )
    hibrido_picos = construir_combinado_hibrido_v1(alvos_picos, vizinhos_6h, excluir_propria_estacao=False)
    escrever_parquet_atomico(
        hibrido_picos,
        cfg.dir_saida_datasets / "combinado_hibrido_v2" / "picos_6h.parquet",
    )

    _copiar_fichas_para_saidas(cfg)

    return {
        **resumo_qc,
        "inmet_secagem_linhas": linhas_secagem,
        "pardig_horas_integridade": mascara_pardig.height,
        "raios_linhas": glm_h.height,
        "metricas_fusao_oof": res_fusao["metricas_oof"],
        "auditoria_onnx": res_fusao["auditoria_onnx"],
        "combinado_hibrido_estacoes_linhas": hibrido_est.height,
        "combinado_hibrido_picos_linhas": hibrido_picos.height,
    }
