# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais de ponta a ponta do orquestrador do Golden Set v2 (`MLP ONNX`)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.observacoes.alinhamento_temporal import escrever_parquet_atomico
from aresta_pipelines.observacoes.orquestrador_observacoes import (
    ConfiguracaoGoldenSet,
    construir_golden_set_v2,
)
from aresta_pipelines.observacoes.qc_secagem_inmet import calcular_pressao_padrao_hpa, calcular_ur_magnus


def _popular_base_sintetica(raiz_parquet: Path) -> None:
    """Cria uma mini base fiel aos schemas de produção cobrindo 6 blocos espaciais e 6 dias."""
    rng = np.random.default_rng(7)
    pontos = [
        ("pico:p1", "pico", "p1", "MG", -20.02, -44.00, 1000.0),
        ("inmet:A001", "inmet", "A001", "MG", -20.00, -44.00, 900.0),
        ("inmet:A002", "inmet", "A002", "MG", -20.70, -44.00, 850.0),
        ("inmet:A003", "inmet", "A003", "SP", -22.20, -46.20, 750.0),
        ("inmet:A004", "inmet", "A004", "RS", -29.20, -51.20, 600.0),
        ("inmet:A005", "inmet", "A005", "AM", -3.20, -60.20, 80.0),
        ("inmet:A006", "inmet", "A006", "BA", -12.60, -41.40, 950.0),
        # Registro privado que JAMAIS pode aparecer nas saídas
        ("priv:cam1", "residencia_camera", "cam1", "MG", -20.01, -44.01, 900.0),
    ]
    escrever_parquet_atomico(
        pl.DataFrame(
            {
                "ponto_id": [p[0] for p in pontos],
                "origem": [p[1] for p in pontos],
                "codigo_origem": [p[2] for p in pontos],
                "uf": [p[3] for p in pontos],
                "latitude": [p[4] for p in pontos],
                "longitude": [p[5] for p in pontos],
                "altitude_m": [p[6] for p in pontos],
            }
        ),
        raiz_parquet / "malha" / "pontos_recorte_a.parquet",
    )

    dir_obs = raiz_parquet / "observacoes"
    inicio = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    horas = [inicio + timedelta(hours=h) for h in range(144)]  # 6 dias p/ CV espaço-temporal

    inmet_rows, cem_rows, pardig_rows, imerg_rows, merge_rows, glm_rows = [], [], [], [], [], []
    for idx_p, (_, orig, cod, uf, lat, lon, alt) in enumerate(pontos):
        if orig != "inmet":
            continue
        p_std = calcular_pressao_padrao_hpa(alt)
        idx_lat_p = round((lat + 90.0) * 10.0)
        idx_lon_p = round((lon % 360.0) * 10.0)
        cell_lat = np.floor(lat * 10.0) / 10.0 + 0.05
        cell_lon = np.floor(lon * 10.0) / 10.0 + 0.05
        for h_i, h_ts in enumerate(horas):
            bloco_i = (h_i // 6) + idx_p
            if bloco_i % 3 == 0:
                mm = 0.0
            elif bloco_i % 3 == 1:
                mm = float(round(rng.uniform(0.3, 1.2), 2))
            else:
                mm = float(round(rng.uniform(2.0, 4.0), 2))
            h_inst = h_i + 1
            t_c = 20.0 + (h_inst % 12) * 0.5
            td_c = 15.0
            inmet_rows.append(
                {
                    "timestamp_utc": h_ts + timedelta(hours=1),
                    "ponto_id": f"inmet:{cod}",
                    "codigo_inmet": cod,
                    "uf": uf,
                    "chuva_mm": mm,
                    "temp_c": t_c,
                    "ponto_orvalho_c": td_c,
                    "umidade_rel_pct": calcular_ur_magnus(t_c, td_c),
                    "vento_vel_ms": 2.5 + (h_inst % 3),
                    "vento_rajada_ms": 5.0 + (h_inst % 3),
                    "vento_dir_graus": float((h_inst * 20) % 360),
                    "radiacao_global_wm2": 400.0 if 11 <= h_ts.hour <= 20 else None,
                    "pressao_estacao_hpa": p_std,
                }
            )
            cem_rows.append(
                {
                    "timestamp_utc": h_ts + timedelta(minutes=10),
                    "cod_estacao": f"C{idx_p:03d}",
                    "uf": uf,
                    "latitude": lat + 0.005,
                    "longitude": lon,
                    "chuva_mm": mm,
                }
            )
            if mm > 0.0:
                pardig_rows.append(
                    {"quadro_utc": h_ts, "idx_lat": idx_lat_p, "idx_lon": idx_lon_p, "chuva_mm": mm * 0.95}
                )
                imerg_rows.append(
                    {
                        "quadro_utc": h_ts,
                        "latitude": float(cell_lat),
                        "longitude": float(cell_lon),
                        "chuva_mm": mm * 0.90,
                        "qualidade_imerg": 0.9,
                    }
                )
                merge_rows.append(
                    {
                        "hora_fim_utc": h_ts + timedelta(hours=1),
                        "latitude": float(cell_lat),
                        "longitude": float(cell_lon),
                        "chuva_mm": mm * 0.80,
                    }
                )
            if mm >= 3.0:
                glm_rows.append(
                    {
                        "timestamp_utc": h_ts + timedelta(minutes=15),
                        "latitude": lat,
                        "longitude": lon,
                        "energia_fj": 25.0,
                    }
                )

    # Quadros PARDIG completos (4 quadros/h), exceto 1 hora com status ausente_404 no último bloco
    quadros_ts = [inicio + timedelta(minutes=15 * q) for q in range(len(horas) * 4)]
    status_q = ["ok"] * len(quadros_ts)
    status_q[-1] = "ausente_404"

    escrever_parquet_atomico(pl.DataFrame(inmet_rows), dir_obs / "inmet" / "ano=2026" / "mes=11" / "dados.parquet")
    escrever_parquet_atomico(
        pl.DataFrame(cem_rows), dir_obs / "cemaden" / "ano=2026" / "mes=11" / "uf=MG" / "dados.parquet"
    )
    escrever_parquet_atomico(
        pl.DataFrame(pardig_rows), dir_obs / "pardig_nrt" / "ano=2026" / "mes=11" / "dia=01" / "dados.parquet"
    )
    escrever_parquet_atomico(
        pl.DataFrame({"quadro_utc": quadros_ts, "status": status_q, "celulas_com_chuva": [6] * len(quadros_ts)}),
        dir_obs / "pardig_nrt" / "ano=2026" / "mes=11" / "dia=01" / "quadros.parquet",
    )
    escrever_parquet_atomico(
        pl.DataFrame(imerg_rows), dir_obs / "nasa_imerg_late" / "ano=2026" / "mes=11" / "dados.parquet"
    )
    escrever_parquet_atomico(
        pl.DataFrame(merge_rows), dir_obs / "inpe_merge" / "ano=2026" / "mes=11" / "dia=01" / "dados.parquet"
    )
    escrever_parquet_atomico(
        pl.DataFrame(glm_rows), dir_obs / "goes19_glm" / "ano=2026" / "mes=11" / "dia=01" / "flashes.parquet"
    )


def test_orquestrador_v2_constroi_golden_set_onnx_glm_cemaden_lags_contiguos_e_fichas(tmp_path: Path):
    raiz_parquet = tmp_path / "parquet"
    _popular_base_sintetica(raiz_parquet)

    cfg = ConfiguracaoGoldenSet(
        dir_observacoes=raiz_parquet / "observacoes",
        caminho_pontos=raiz_parquet / "malha" / "pontos_recorte_a.parquet",
        dir_saida_datasets=raiz_parquet / "observacoes_limpas",
        dir_saida_modelos=tmp_path / "modelos" / "golden_set_v2",
        inicio_utc=datetime(2026, 11, 1, 0, 0, tzinfo=UTC),
        fim_utc=datetime(2026, 11, 7, 0, 0, tzinfo=UTC),
        n_splits=5,
        dim_oculta_onnx=16,
        epocas_onnx=10,
        embargo_dias=1,
    )

    resumo = construir_golden_set_v2(cfg)

    assert resumo["inmet_dias_aprovados"] > 0
    assert resumo["combinado_hibrido_picos_linhas"] > 0
    # Privacidade estrita: 1 pico + 6 INMET + 6 CEMADEN = 13 alvos públicos (zero residencia_camera!)
    assert resumo["raios_linhas"] == 13 * 144

    # Confirma presença dos datasets v2 e das Fichas Técnicas copiadas junto às saídas
    for ds in (
        "inmet_limpo_v1",
        "cemaden_limpo_v1",
        "combinado_pontual_v1",
        "inpe_merge_calibrado_v1",
        "pardig_nrt_calibrado_v1",
        "combinado_areal_0p10_v2",
        "combinado_hibrido_v2",
        "raios_glm_horario_v1",
    ):
        assert (cfg.dir_saida_datasets / ds / "FICHA_TECNICA.md").exists(), ds

    # Confirma GLM real atribuído às estações CEMADEN (correção estrutural do bug v1!)
    df_oof = pl.read_parquet(cfg.dir_saida_datasets / "combinado_areal_0p10_v2" / "chuva_6h_oof.parquet")
    cem_glm_pos = df_oof.filter(
        pl.col("alvo_id").str.starts_with("cemaden:") & (pl.col("glm_flashes_25km") > 0)
    )
    assert cem_glm_pos.height > 0
    assert not (df_oof["alvo_id"] == "priv:cam1").any()

    # Confirma preservação de NaN autêntico no primeiro lag e no bloco PARDIG com quadro 404
    primeiro_bloco = df_oof.filter(pl.col("bloco_6h_utc") == datetime(2026, 11, 1, 0, 0, tzinfo=UTC))
    assert primeiro_bloco["merge_lag1_mm"].is_null().all()
    ultimo_bloco = df_oof.filter(pl.col("bloco_6h_utc") == datetime(2026, 11, 6, 18, 0, tzinfo=UTC))
    assert ultimo_bloco["pardig_mm"].is_null().all()
    assert np.all(np.isfinite(ultimo_bloco["chuva_mm"].to_numpy()))

    # Verifica alinhamento exato do INMET secagem (instantâneas vs acumuladas)
    df_sec = pl.read_parquet(cfg.dir_saida_datasets / "inmet_limpo_v1" / "secagem_horario.parquet")
    linha_12z = df_sec.filter(
        (pl.col("codigo_inmet") == "A001") & (pl.col("hora_utc") == datetime(2026, 11, 1, 12, 0, tzinfo=UTC))
    )
    assert linha_12z["temp_c"][0] == 20.0
    assert linha_12z["radiacao_global_wm2"][0] == 400.0

    # Artefatos ONNX v2 únicos (zero XGBoost .ubj!)
    assert (cfg.dir_saida_modelos / "combinado_areal_v2_mlp_onnx.onnx").exists()
    assert (cfg.dir_saida_modelos / "manifesto.json").exists()
    assert (cfg.dir_saida_modelos / "mlp_residual_onnx_v2.md").exists()
    assert (cfg.dir_saida_modelos / "arquitetura_mlp_multihead_onnx.md").exists()
    assert not (cfg.dir_saida_modelos / "xgboost_hurdle_causal").exists()
