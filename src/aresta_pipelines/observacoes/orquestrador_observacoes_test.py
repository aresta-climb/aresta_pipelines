# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais de ponta a ponta do orquestrador do Golden Set v1."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.observacoes.alinhamento_temporal import escrever_parquet_atomico
from aresta_pipelines.observacoes.orquestrador_observacoes import (
    ConfiguracaoGoldenSet,
    construir_golden_set_v1,
)
from aresta_pipelines.observacoes.qc_secagem_inmet import calcular_pressao_padrao_hpa, calcular_ur_magnus


def _popular_base_sintetica(raiz_parquet: Path) -> None:
    """Cria uma mini base fiel aos schemas de produção cobrindo 6 blocos espaciais e 2 dias."""
    rng = np.random.default_rng(7)
    pontos = [
        ("pico:p1", "pico", "p1", "MG", -20.02, -44.00, 1000.0),
        ("inmet:A001", "inmet", "A001", "MG", -20.00, -44.00, 900.0),
        ("inmet:A002", "inmet", "A002", "MG", -20.70, -44.00, 850.0),
        ("inmet:A003", "inmet", "A003", "SP", -22.20, -46.20, 750.0),
        ("inmet:A004", "inmet", "A004", "RS", -29.20, -51.20, 600.0),
        ("inmet:A005", "inmet", "A005", "AM", -3.20, -60.20, 80.0),
        ("inmet:A006", "inmet", "A006", "BA", -12.60, -41.40, 950.0),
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
    horas = [inicio + timedelta(hours=h) for h in range(48)]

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
            # Em INMET, timestamp_utc=H+1 traz acumulado de [H, H+1) e instantânea de H+1 exato:
            # usamos temperatura dependente de (h_i + 1) para comprovar ausência de shift -1h!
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
                glm_rows.append({"timestamp_utc": h_ts + timedelta(minutes=15), "latitude": lat, "longitude": lon, "energia_fj": 25.0})

    escrever_parquet_atomico(pl.DataFrame(inmet_rows), dir_obs / "inmet" / "ano=2026" / "mes=11" / "dados.parquet")
    escrever_parquet_atomico(pl.DataFrame(cem_rows), dir_obs / "cemaden" / "ano=2026" / "mes=11" / "uf=MG" / "dados.parquet")
    escrever_parquet_atomico(pl.DataFrame(pardig_rows), dir_obs / "pardig_nrt" / "ano=2026" / "mes=11" / "dia=01" / "dados.parquet")
    escrever_parquet_atomico(
        pl.DataFrame({"quadro_utc": horas, "status": ["ok"] * len(horas), "celulas_com_chuva": [6] * len(horas)}),
        dir_obs / "pardig_nrt" / "ano=2026" / "mes=11" / "dia=01" / "quadros.parquet",
    )
    escrever_parquet_atomico(pl.DataFrame(imerg_rows), dir_obs / "nasa_imerg_late" / "ano=2026" / "mes=11" / "dados.parquet")
    escrever_parquet_atomico(pl.DataFrame(merge_rows), dir_obs / "inpe_merge" / "ano=2026" / "mes=11" / "dia=01" / "dados.parquet")
    escrever_parquet_atomico(pl.DataFrame(glm_rows), dir_obs / "goes19_glm" / "ano=2026" / "mes=11" / "dia=01" / "flashes.parquet")


def test_orquestrador_constroi_todos_os_datasets_modelos_e_copia_fichas_tecnicas(tmp_path: Path):
    raiz_parquet = tmp_path / "parquet"
    _popular_base_sintetica(raiz_parquet)

    cfg = ConfiguracaoGoldenSet(
        dir_observacoes=raiz_parquet / "observacoes",
        caminho_pontos=raiz_parquet / "malha" / "pontos_recorte_a.parquet",
        dir_saida_datasets=raiz_parquet / "observacoes_limpas",
        dir_saida_modelos=tmp_path / "modelos" / "golden_set_v1",
        inicio_utc=datetime(2026, 11, 1, 0, 0, tzinfo=UTC),
        fim_utc=datetime(2026, 11, 3, 0, 0, tzinfo=UTC),
        n_splits=5,
        n_estimadores_xgb=15,
        exportar_onnx=True,
        epocas_onnx=15,
    )

    resumo = construir_golden_set_v1(cfg)

    assert resumo["inmet_dias_aprovados"] > 0
    assert resumo["raios_linhas"] == 7 * 48
    assert resumo["combinado_hibrido_picos_linhas"] > 0

    # Confirma presença dos datasets e das Fichas Técnicas copiadas junto às saídas
    for ds in (
        "inmet_limpo_v1",
        "cemaden_limpo_v1",
        "combinado_pontual_v1",
        "inpe_merge_calibrado_v1",
        "pardig_nrt_calibrado_v1",
        "combinado_areal_0p10_v1",
        "combinado_hibrido_v1",
        "raios_glm_horario_v1",
    ):
        assert (cfg.dir_saida_datasets / ds / "FICHA_TECNICA.md").exists(), ds

    assert (cfg.dir_saida_datasets / "inmet_limpo_v1" / "secagem_horario.parquet").exists()
    df_sec = pl.read_parquet(cfg.dir_saida_datasets / "inmet_limpo_v1" / "secagem_horario.parquet")
    # Verifica alinhamento exato: em hora_utc=12:00Z, temp_c vem da leitura instantânea das 12:00Z (h_inst=12 -> 20.0),
    # enquanto radiacao_global_wm2 vem do acumulado [12:00, 13:00) registrado em timestamp_utc=13:00Z (400.0 W/m²)!
    linha_12z = df_sec.filter(
        (pl.col("codigo_inmet") == "A001") & (pl.col("hora_utc") == datetime(2026, 11, 1, 12, 0, tzinfo=UTC))
    )
    assert linha_12z.height == 1
    assert linha_12z["temp_c"][0] == 20.0
    assert linha_12z["radiacao_global_wm2"][0] == 400.0
    linha_11z = df_sec.filter(
        (pl.col("codigo_inmet") == "A001") & (pl.col("hora_utc") == datetime(2026, 11, 1, 11, 0, tzinfo=UTC))
    )
    assert linha_11z["temp_c"][0] == 25.5  # 20.0 + 11 * 0.5 (sem deslocamento -1h!)
    assert linha_11z["radiacao_global_wm2"][0] == 400.0  # acumulado [11:00, 12:00) vindo das 12:00Z!
    assert (cfg.dir_saida_datasets / "google_pardig" / "mascara_integridade_horaria.parquet").exists()
    assert (cfg.dir_saida_modelos / "inpe_merge_qm_regional.json").exists()
    assert (cfg.dir_saida_modelos / "pardig_nrt_qm_regional.json").exists()
    assert (cfg.dir_saida_modelos / "xgboost_hurdle_causal" / "manifesto.json").exists()
    assert (cfg.dir_saida_modelos / "mlp_residual_causal_v1.onnx").exists()
    assert (cfg.dir_saida_modelos / "xgboost_hurdle_causal_v1.md").exists()
    assert (cfg.dir_saida_modelos / "mlp_residual_onnx_v1.md").exists()
