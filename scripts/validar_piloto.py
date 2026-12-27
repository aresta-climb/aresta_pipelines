# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Validação de sanidade física e integridade das saídas do teste-piloto via DuckDB."""

from __future__ import annotations

import duckdb

from aresta_pipelines.configuracao import DIR_PILOTO


def validar_piloto() -> None:
    con = duckdb.connect(":memory:")

    print("=== 1. INMET PILOTO (2026-11-20) ===")
    p_inmet = str(DIR_PILOTO / "inmet" / "**" / "dados.parquet").replace("\\", "/")
    print(
        con.execute(
            f"""
            SELECT
                COUNT(*) AS linhas,
                COUNT(DISTINCT codigo_inmet) AS estacoes,
                ROUND(MIN(temp_c), 1) AS t_min,
                ROUND(MAX(temp_c), 1) AS t_max,
                ROUND(MIN(chuva_mm), 2) AS chuva_min,
                ROUND(MAX(chuva_mm), 2) AS chuva_max,
                ROUND(MAX(radiacao_global_wm2), 1) AS rad_max_wm2
            FROM read_parquet('{p_inmet}')
            """
        ).fetchdf().to_string(index=False)
    )

    print("\n=== 2. PARDIG-NRT PILOTO (2026-12-20, Brasil inteiro) ===")
    p_pardig = str(DIR_PILOTO / "pardig_nrt" / "**" / "dados.parquet").replace("\\", "/")
    print(
        con.execute(
            f"""
            SELECT
                COUNT(*) AS celulas_chuva_pos,
                COUNT(DISTINCT quadro_utc) AS quadros_com_chuva,
                ROUND(MIN(chuva_mm), 4) AS mm_min,
                ROUND(MAX(chuva_mm), 2) AS mm_max,
                ROUND(AVG(chuva_mm), 3) AS mm_media
            FROM read_parquet('{p_pardig}')
            """
        ).fetchdf().to_string(index=False)
    )

    print("\n=== 3. WEATHERNEXT 3 GCS PILOTO (2026-12-20 00Z) ===")
    p_wn = str(DIR_PILOTO / "weathernext_3" / "**" / "dados.parquet").replace("\\", "/")
    print(
        con.execute(
            f"""
            SELECT
                COUNT(*) AS linhas,
                COUNT(DISTINCT celula_id) AS celulas,
                MIN(lead_hours) AS lead_min,
                MAX(lead_hours) AS lead_max,
                ROUND(MIN(temp_c), 1) AS t_min,
                ROUND(MAX(temp_c), 1) AS t_max,
                ROUND(MIN(chuva_mm), 3) AS chuva_min,
                ROUND(MAX(chuva_mm), 2) AS chuva_max,
                ROUND(MAX(chuva_imerg_mm), 2) AS imerg_max,
                ROUND(MAX(radiacao_solar_wm2), 1) AS rad_max_wm2
            FROM read_parquet('{p_wn}')
            """
        ).fetchdf().to_string(index=False)
    )

    print("\n=== 4. OPEN-METEO S3 PILOTO (2026-12-20 1200Z) ===")
    for pasta in sorted((DIR_PILOTO / "open_meteo").glob("modelo=*")):
        modelo = pasta.name.removeprefix("modelo=")
        p = str(pasta / "**" / "dados.parquet").replace("\\", "/")
        row = con.execute(
            f"""
            SELECT
                COUNT(*) AS linhas,
                COUNT(DISTINCT celula_id) AS celulas,
                MIN(lead_hours) AS l_min,
                MAX(lead_hours) AS l_max,
                ROUND(MIN(temperature_2m), 1) AS t_min,
                ROUND(MAX(temperature_2m), 1) AS t_max,
                ROUND(MIN(precipitation), 3) AS p_min,
                ROUND(MAX(precipitation), 2) AS p_max
            FROM read_parquet('{p}')
            """
        ).fetchone()
        print(
            f"  {modelo:32s} | linhas={row[0]:7d} | cel={row[1]:4d} | lead={row[2]:2d}..{row[3]:3d}h | "
            f"T=[{row[4]:4.1f}..{row[5]:4.1f}]°C | P=[{row[6]:.3f}..{row[7]:5.2f}]mm"
        )
    con.close()


if __name__ == "__main__":
    validar_piloto()
