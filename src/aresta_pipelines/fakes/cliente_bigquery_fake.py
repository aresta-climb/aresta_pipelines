# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Fake determinístico do cliente Google BigQuery para testes de `dryRun` sem mocks."""

from __future__ import annotations

from dataclasses import dataclass

from google.cloud import bigquery


@dataclass(frozen=True)
class TrabalhoBigQueryFake:
    """Job BigQuery determinístico retornando a contagem de bytes configurada."""

    total_bytes_processed: int | None


class ClienteBigQueryFake:
    """Fake determinístico fiel ao contrato de `google.cloud.bigquery.Client.query`."""

    def __init__(self, bytes_por_consulta: int = 1024**3) -> None:
        self._bytes_por_consulta = bytes_por_consulta
        self.consultas_registradas: list[tuple[str, bigquery.QueryJobConfig]] = []

    def query(
        self,
        query: str,
        job_config: bigquery.QueryJobConfig,
    ) -> TrabalhoBigQueryFake:
        """Valida `dry_run=True`, registra a consulta e devolve o job determinístico."""
        if not job_config.dry_run:
            raise AssertionError("ClienteBigQueryFake aceita apenas consultas dry_run=True.")
        self.consultas_registradas.append((query, job_config))
        return TrabalhoBigQueryFake(total_bytes_processed=self._bytes_por_consulta)
