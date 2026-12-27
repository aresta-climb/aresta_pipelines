# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes contratuais do `ClienteBigQueryFake`."""

from __future__ import annotations

import pytest
from google.cloud import bigquery

from aresta_pipelines.fakes.cliente_bigquery_fake import ClienteBigQueryFake


def test_cliente_bigquery_fake_executa_dry_run_e_rejeita_consulta_faturavel():
    fake = ClienteBigQueryFake(bytes_por_consulta=4096)
    cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = fake.query("SELECT 1", job_config=cfg)
    assert job.total_bytes_processed == 4096
    assert len(fake.consultas_registradas) == 1

    with pytest.raises(AssertionError):
        fake.query("SELECT 1", job_config=bigquery.QueryJobConfig(dry_run=False))
