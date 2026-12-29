# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais da fusão areal causal 5-Fold (XGBoost Hurdle + Satélite Puro + ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake
from aresta_pipelines.observacoes.fusao_areal_5fold import (
    prever_fusao_operacional,
    prever_mlp_onnx,
    treinar_e_exportar_mlp_onnx,
    treinar_fusao_areal_5fold,
)


def _dataset_sintetico_5fold(n_blocos: int = 10, linhas_por_bloco: int = 30) -> pl.DataFrame:
    rng = np.random.default_rng(123)
    linhas = []
    for b in range(n_blocos):
        lat = -20.0 - b * 0.7
        lon = -44.0 - (b % 3) * 0.7
        uf = "MG" if b % 2 == 0 else "AM"
        for i in range(linhas_por_bloco):
            chove = rng.random() < 0.45
            obs = float(rng.exponential(8.0) + 0.3) if chove else 0.0
            merge = max(0.0, obs * 0.8 + float(rng.normal(0.0, 0.3))) if chove else 0.0
            pardig = max(0.0, obs * 0.95 + float(rng.normal(0.0, 0.5))) if chove else 0.0
            imerg = max(0.0, obs * 0.9 + float(rng.normal(0.0, 0.6))) if chove else 0.0
            glm = float(rng.poisson(4)) if obs >= 5.0 else 0.0
            linhas.append(
                {
                    "uf": uf,
                    "latitude": lat,
                    "longitude": lon,
                    "hora_utc_int": (i * 6) % 24,
                    "merge_mm": merge,
                    "merge_lag1_mm": merge * 0.3,
                    "pardig_mm": pardig,
                    "pardig_lag1_mm": pardig * 0.3,
                    "imerg_mm": imerg,
                    "imerg_lag1_mm": imerg * 0.3,
                    "imerg_qualidade": 0.9,
                    "glm_flashes_25km": glm,
                    "glm_lag1_25km": glm * 0.2,
                    "chuva_obs_mm": obs,
                }
            )
    return pl.DataFrame(linhas)


def test_xgboost_hurdle_causal_5fold_produz_oof_probabilidades_monotonicas_e_fallback_sentry(tmp_path: Path):
    df = _dataset_sintetico_5fold()

    # Quando: treinamos os dois perfis (com MERGE e contingência Satélite Puro) em 5-Fold espacial
    res = treinar_fusao_areal_5fold(df, dir_modelos=tmp_path / "modelos", n_splits=5, n_estimadores=25)

    oof = res["oof_com_merge"]
    assert oof.height == df.height
    assert {"chuva_mm", "prob_chuva_0p2mm", "prob_chuva_2mm", "prob_chuva_10mm", "modo_fusao"} <= set(oof.columns)
    assert (oof["chuva_mm"] >= 0.0).all()
    assert (oof["prob_chuva_0p2mm"] >= oof["prob_chuva_2mm"]).all()
    assert (oof["prob_chuva_2mm"] >= oof["prob_chuva_10mm"]).all()
    assert (oof["modo_fusao"] == "com_merge").all()
    assert res["metricas_oof"]["com_merge"]["correlacao_r"] > 0.75
    assert 0.85 <= res["metricas_oof"]["com_merge"]["vies_multiplicativo"] <= 1.15
    assert res["metricas_oof"]["satelite_puro"]["correlacao_r"] > 0.70

    # Modo operacional com MERGE disponível vs indisponível (reporta contingência ao Sentry)
    srv_sentry = ServidorHttpFake()
    srv_sentry.registrar("/api/99/envelope/", b'{"id":"ok"}', "application/json")
    with srv_sentry:
        host_porta = srv_sentry.url_base.removeprefix("http://")
        dsn_fake = f"http://chave@{host_porta}/99"

        prev_normal = prever_fusao_operacional(
            df.head(5),
            dir_modelos=tmp_path / "modelos",
            merge_disponivel=True,
            dsn_sentry=dsn_fake,
        )
        assert (prev_normal["modo_fusao"] == "com_merge").all()
        assert len(srv_sentry.requisicoes) == 0

        prev_fb = prever_fusao_operacional(
            df.head(5),
            dir_modelos=tmp_path / "modelos",
            merge_disponivel=False,
            dsn_sentry=dsn_fake,
        )
        assert (prev_fb["modo_fusao"] == "satelite_puro").all()
        assert len(srv_sentry.corpos_post) == 1
        assert b"fallback_satelite_puro" in srv_sentry.corpos_post[0][1]


def test_exportador_opcional_mlp_residual_onnx_roda_em_cpu_com_paridade_numerica(tmp_path: Path):
    df = _dataset_sintetico_5fold(n_blocos=6, linhas_por_bloco=25)
    caminho_onnx = tmp_path / "mlp_residual_causal.onnx"

    res_onnx = treinar_e_exportar_mlp_onnx(df, destino_onnx=caminho_onnx, epocas=40)
    assert caminho_onnx.exists()
    assert res_onnx["tamanho_bytes"] > 0

    prev = prever_mlp_onnx(df.head(10), caminho_onnx=caminho_onnx)
    assert prev.height == 10
    assert (prev["chuva_mm"] >= 0.0).all()
    assert (prev["prob_chuva_0p2mm"] >= prev["prob_chuva_2mm"]).all()
    assert (prev["prob_chuva_2mm"] >= prev["prob_chuva_10mm"]).all()
    assert res_onnx["erro_max_paridade"] < 1e-4
    assert res_onnx["correlacao_treino"] > 0.70
