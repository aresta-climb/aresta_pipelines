# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Auditoria de completude, tamanho em disco e sanidade física da base local Parquet via DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb

from aresta_pipelines.configuracao import DIR_PARQUET, DIR_PILOTO


def resumir_diretorio_parquet(raiz: Path | None = None) -> list[dict[str, object]]:
    """Lista todas as tabelas/modelos sob `dados/parquet/` com contagem de arquivos, linhas e MB."""
    base = raiz or DIR_PARQUET
    if not base.exists():
        return []

    alvos: list[tuple[str, Path]] = [
        ("observacoes/inmet", base / "observacoes" / "inmet"),
        ("observacoes/cemaden", base / "observacoes" / "cemaden"),
        ("observacoes/pardig_nrt", base / "observacoes" / "pardig_nrt"),
        ("previsoes/weathernext_3", base / "previsoes" / "weathernext_3"),
    ]
    dir_om = base / "previsoes" / "open_meteo"
    if dir_om.exists():
        for pasta_modelo in sorted(dir_om.glob("modelo=*")):
            alvos.append((f"previsoes/open_meteo/{pasta_modelo.name}", pasta_modelo))

    con = duckdb.connect(":memory:")
    relatorio: list[dict[str, object]] = []
    try:
        for nome, pasta in alvos:
            arqs = sorted(pasta.rglob("dados.parquet")) if pasta.exists() else []
            if not arqs:
                relatorio.append(
                    {"conjunto": nome, "arquivos_parquet": 0, "linhas": 0, "tamanho_mb": 0.0}
                )
                continue
            bytes_totais = sum(a.stat().st_size for a in arqs)
            glob_str = str(pasta / "**" / "dados.parquet").replace("\\", "/")
            linhas = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{glob_str}')").fetchone()[0])
            relatorio.append(
                {
                    "conjunto": nome,
                    "arquivos_parquet": len(arqs),
                    "linhas": linhas,
                    "tamanho_mb": round(bytes_totais / (1024 * 1024), 2),
                }
            )
    finally:
        con.close()
    return relatorio


def validar_sanidade_piloto(dir_piloto: Path = DIR_PILOTO) -> dict[str, object]:
    """Audita faixas físicas e contagens das saídas do teste-piloto no DuckDB."""
    con = duckdb.connect(":memory:")
    relatorio: dict[str, object] = {}
    try:
        p_inmet = str(dir_piloto / "inmet" / "**" / "dados.parquet").replace("\\", "/")
        r_inmet = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT codigo_inmet),
                   ROUND(MIN(temp_c), 1), ROUND(MAX(temp_c), 1),
                   ROUND(MIN(chuva_mm), 2), ROUND(MAX(chuva_mm), 2),
                   ROUND(MAX(radiacao_global_wm2), 1)
            FROM read_parquet('{p_inmet}')
            """
        ).fetchone()
        relatorio["inmet"] = {
            "linhas": int(r_inmet[0]),
            "estacoes": int(r_inmet[1]),
            "temp_min_c": r_inmet[2],
            "temp_max_c": r_inmet[3],
            "chuva_min_mm": r_inmet[4],
            "chuva_max_mm": r_inmet[5],
            "rad_max_wm2": r_inmet[6],
        }

        p_pardig = str(dir_piloto / "pardig_nrt" / "**" / "dados.parquet").replace("\\", "/")
        r_pardig = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT quadro_utc),
                   ROUND(MIN(chuva_mm), 4), ROUND(MAX(chuva_mm), 2)
            FROM read_parquet('{p_pardig}')
            """
        ).fetchone()
        relatorio["pardig_nrt"] = {
            "celulas_chuva_pos": int(r_pardig[0]),
            "quadros_com_chuva": int(r_pardig[1]),
            "mm_min": r_pardig[2],
            "mm_max": r_pardig[3],
        }

        p_wn = str(dir_piloto / "weathernext_3" / "**" / "dados.parquet").replace("\\", "/")
        r_wn = con.execute(
            f"""
            SELECT COUNT(*), COUNT(DISTINCT celula_id), COUNT(DISTINCT reference_time_utc),
                   MIN(lead_hours), MAX(lead_hours),
                   ROUND(MIN(temp_c), 1), ROUND(MAX(temp_c), 1),
                   ROUND(MIN(chuva_mm), 3), ROUND(MAX(chuva_mm), 2)
            FROM read_parquet('{p_wn}')
            """
        ).fetchone()
        relatorio["weathernext_3"] = {
            "linhas": int(r_wn[0]),
            "celulas": int(r_wn[1]),
            "rodadas": int(r_wn[2]),
            "lead_min_h": int(r_wn[3]),
            "lead_max_h": int(r_wn[4]),
            "temp_min_c": r_wn[5],
            "temp_max_c": r_wn[6],
            "chuva_min_mm": r_wn[7],
            "chuva_max_mm": r_wn[8],
        }

        modelos_om: dict[str, dict[str, object]] = {}
        for pasta in sorted((dir_piloto / "open_meteo").glob("modelo=*")):
            modelo = pasta.name.removeprefix("modelo=")
            p = str(pasta / "**" / "dados.parquet").replace("\\", "/")
            cols = {
                row[0]
                for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p}')").fetchall()
            }
            expr_t = (
                "ROUND(MIN(temperature_2m), 1), ROUND(MAX(temperature_2m), 1)"
                if "temperature_2m" in cols
                else "NULL, NULL"
            )
            expr_p = (
                "ROUND(MIN(precipitation), 3), ROUND(MAX(precipitation), 2)"
                if "precipitation" in cols
                else "NULL, NULL"
            )
            row = con.execute(
                f"""
                SELECT COUNT(*), COUNT(DISTINCT celula_id), MIN(lead_hours), MAX(lead_hours),
                       {expr_t}, {expr_p}
                FROM read_parquet('{p}')
                """
            ).fetchone()
            modelos_om[modelo] = {
                "linhas": int(row[0]),
                "celulas": int(row[1]),
                "lead_min_h": int(row[2]),
                "lead_max_h": int(row[3]),
                "temp_min_c": row[4],
                "temp_max_c": row[5],
                "chuva_min_mm": row[6],
                "chuva_max_mm": row[7],
            }
        relatorio["open_meteo"] = modelos_om
    finally:
        con.close()
    return relatorio
