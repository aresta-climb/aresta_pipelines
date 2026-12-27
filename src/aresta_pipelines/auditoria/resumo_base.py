# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Auditoria de completude, tamanho em disco e sanidade física da base local Parquet via DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb

from aresta_pipelines.configuracao import DIR_PARQUET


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
                    {
                        "conjunto": nome,
                        "arquivos_parquet": 0,
                        "linhas": 0,
                        "tamanho_mb": 0.0,
                    }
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
