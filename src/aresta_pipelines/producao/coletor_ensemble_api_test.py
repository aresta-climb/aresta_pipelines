# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor `ensemble-api` (proxy `vm-servicos` e micro-lotes espaçados)."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime

import polars as pl
import pytest

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.fakes.servidor_http_fake import ServidorHttpFake
from aresta_pipelines.producao.coletor_ensemble_api import (
    MODELOS_ENSEMBLE_API,
    DefinicaoEnsembleApi,
    calcular_pausa_segura_lote_s,
    coletar_modelo_ensemble_api,
)
from aresta_pipelines.producao.pontos_producao import PontoProducao


def test_coletar_modelo_ensemble_api_gera_membros_brutos_quantis_cape_e_respeita_lotes():
    assert len(MODELOS_ENSEMBLE_API) == 6
    assert "google_weathernext2_ensemble" not in {m.fonte_id for m in MODELOS_ENSEMBLE_API}

    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    init_ts = int(datetime(2026, 12, 28, 0, 0, tzinfo=UTC).timestamp())
    meta = {
        "last_run_initialisation_time": init_ts,
        "last_run_availability_time": init_ts + 28_800,
    }
    srv.registrar("/data/cmc_gem_geps/static/meta.json", json.dumps(meta).encode())

    payload_cel = {
        "hourly": {
            "time": ["2026-12-28T00:00", "2026-12-28T03:00"],
            "precipitation_member01": [0.0, 0.5],
            "precipitation_member02": [None, 5.0],
            "precipitation_member03": [None, 12.0],
            "temperature_2m_member01": [None, 22.0],
            "temperature_2m_member02": [None, 24.0],
            "relative_humidity_2m_member01": [70.0, 65.0],
            "wind_speed_10m_member01": [10.0, 15.0],
            "cape_member01": [100.0, 600.0],
            "cape_member02": [200.0, 1200.0],
        }
    }
    payload_so_null = {
        "hourly": {
            "time": ["2026-12-28T00:00"],
            "cape_member01": [None],
        }
    }
    # 2 pontos públicos em lotes de tamanho 1 -> testa paginação de micro-lotes com pausa!
    pub = [PontoProducao("publico", -19.5, -43.5), PontoProducao("publico", -22.5, -43.0)]
    cal = [PontoProducao("calibracao", -25.0, -49.0)]

    # O servidor registra 3 URLs (lote 1 pub, lote 2 pub, lote 1 cal)
    # Na grade 0.5° (361x720): -19.5/-43.5, -22.5/-43.0, -25.0/-49.0
    vars_q = "precipitation,temperature_2m,relative_humidity_2m,wind_speed_10m,cape"
    for lat_s, lon_s, corpo in (
        ("-25.0000", "-49.0000", {"hourly": {"time": []}}),  # testa retorno vazio ignorado
        ("-22.5000", "-43.0000", payload_cel),
        ("-19.5000", "-43.5000", [payload_cel]),
    ):
        srv.registrar(
            f"/v1/ensemble?latitude={lat_s}&longitude={lon_s}&models=gem_global&hourly={vars_q}&forecast_days=7&timezone=GMT",
            json.dumps(corpo).encode(),
            "application/json",
        )
    # Também testa payload sem bloco hourly
    spec_sem_hourly = DefinicaoEnsembleApi(
        "sem_h", "gem_global", "cmc_gem_geps", ("cape",), 0.5, 361, 720
    )
    srv.registrar(
        "/v1/ensemble?latitude=-19.5000&longitude=-43.5000&models=gem_global&hourly=cape&forecast_days=7&timezone=GMT",
        json.dumps({"latitude": -19.5}).encode(),
    )
    spec_nulo = DefinicaoEnsembleApi(
        "so_nulo", "gem_global", "cmc_gem_geps", ("cape",), 0.5, 361, 720
    )
    srv.registrar(
        "/v1/ensemble?latitude=-22.5000&longitude=-43.0000&models=gem_global&hourly=cape&forecast_days=7&timezone=GMT",
        json.dumps(payload_so_null).encode(),
    )

    spec = DefinicaoEnsembleApi(
        "cmc_gem_geps",
        "gem_global",
        "cmc_gem_geps",
        ("precipitation", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "cape"),
        0.5,
        361,
        720,
    )
    spec_404 = DefinicaoEnsembleApi("x404", "gem_global", "nao_existe", ("cape",), 0.5, 361, 720)

    with srv:
        assert asyncio.run(
            coletar_modelo_ensemble_api(
                spec_404, 0, pub, [], r2, f"{srv.url_base}/v1/ensemble", url_base_s3=srv.url_base, atraso_retry_s=0.01
            )
        )["status"] == "meta_ausente"

        assert asyncio.run(
            coletar_modelo_ensemble_api(
                spec, init_ts, pub, [], r2, f"{srv.url_base}/v1/ensemble", url_base_s3=srv.url_base
            )
        )["status"] == "sem_rodada_nova"

        r_ok = asyncio.run(
            coletar_modelo_ensemble_api(
                spec,
                0,
                pub,
                cal,
                r2,
                url_ensemble_api=f"{srv.url_base}/v1/ensemble",
                token_proxy="tok_proxy_teste",
                cf_access_client_id="cid_zt_teste",
                cf_access_client_secret="csec_zt_teste",
                url_base_s3=srv.url_base,
                tamanho_lote=1,
                pausa_entre_lotes_s=0.001,
                atraso_retry_s=0.01,
            )
        )
        r_sh = asyncio.run(
            coletar_modelo_ensemble_api(
                spec_sem_hourly,
                0,
                [pub[0]],
                [],
                r2,
                url_ensemble_api=f"{srv.url_base}/v1/ensemble",
                url_base_s3=srv.url_base,
                tamanho_lote=1,
                pausa_entre_lotes_s=0.0,
            )
        )
        r_nulo = asyncio.run(
            coletar_modelo_ensemble_api(
                spec_nulo,
                0,
                [pub[1]],
                [],
                r2,
                url_ensemble_api=f"{srv.url_base}/v1/ensemble",
                url_base_s3=srv.url_base,
                tamanho_lote=1,
                pausa_entre_lotes_s=0.0,
            )
        )

    assert r_ok["status"] == "ok"
    assert len(r_ok["chaves"]) == 1  # cal teve hourly.time=[] e foi ignorado
    assert r_sh["chaves"] == []
    assert len(r_nulo["chaves"]) == 1

    df = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_ok["chaves"][0])))
    r3 = df.filter(pl.col("lead_hours") == 3)
    assert r3.height == 2
    assert abs(float(r3["prob_chuva_0p2mm"][0]) - 1.0) < 1e-4
    assert abs(float(r3["prob_chuva_2mm"][0]) - (2.0 / 3.0)) < 1e-3
    assert abs(float(r3["prob_chuva_10mm"][0]) - (1.0 / 3.0)) < 1e-3
    assert abs(float(r3["prob_cape_500"][0]) - 1.0) < 1e-4
    assert abs(float(r3["prob_cape_1000"][0]) - 0.5) < 1e-4
    assert r3["chuva_membros_mm"][0].to_list() == [0.5, 5.0, 12.0]

    hdrs_ensemble = [
        hdrs
        for path, hdrs in srv.cabecalhos_requisicoes
        if path.startswith("/v1/ensemble") and hdrs.get("authorization") == "Bearer tok_proxy_teste"
    ]
    assert len(hdrs_ensemble) == 3
    for h in hdrs_ensemble:
        assert h.get("cf-access-client-id") == "cid_zt_teste"
        assert h.get("cf-access-client-secret") == "csec_zt_teste"

    hdrs_meta = [
        hdrs
        for path, hdrs in srv.cabecalhos_requisicoes
        if path.startswith("/data/cmc_gem_geps/static/meta.json")
    ]
    assert hdrs_meta
    for h in hdrs_meta:
        assert "authorization" not in h
        assert "cf-access-client-id" not in h
        assert "cf-access-client-secret" not in h


def test_coletar_modelo_ensemble_api_falha_rapido_com_credencial_zero_trust_incompleta():
    r2 = ClienteR2Fake()
    spec = DefinicaoEnsembleApi("cmc_gem_geps", "gem_global", "cmc_gem_geps", ("cape",), 0.5, 361, 720)
    pub = [PontoProducao("publico", -19.5, -43.5)]

    with pytest.raises(ValueError, match="CF-Access"):
        asyncio.run(
            coletar_modelo_ensemble_api(
                spec, 0, pub, [], r2, cf_access_client_id="apenas_id", cf_access_client_secret=None
            )
        )

    with pytest.raises(ValueError, match="CF-Access"):
        asyncio.run(
            coletar_modelo_ensemble_api(
                spec, 0, pub, [], r2, cf_access_client_id=None, cf_access_client_secret="apenas_secret"
            )
        )


def test_calcular_pausa_segura_e_cadencia_adaptativa_com_erro_429_sem_vazar_coordenadas():
    spec_icon = next(m for m in MODELOS_ENSEMBLE_API if m.fonte_id == "dwd_icon_global_eps")
    spec_aigefs = next(m for m in MODELOS_ENSEMBLE_API if m.fonte_id == "ncep_aigefs025")
    # icon_global: 5 locais * (7/14) * (4 * 40 / 10) = 40 chamadas ponderadas -> (40 / 420) * 60 = 5.714s
    assert abs(calcular_pausa_segura_lote_s(spec_icon, tamanho_lote=5, forecast_days=7) - (40.0 / 420.0 * 60.0)) < 1e-6
    assert calcular_pausa_segura_lote_s(spec_aigefs, tamanho_lote=5, forecast_days=7) > 3.0

    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    init_ts = int(datetime(2026, 12, 28, 0, 0, tzinfo=UTC).timestamp())
    srv.registrar(
        "/data/cmc_gem_geps/static/meta.json",
        json.dumps({"last_run_initialisation_time": init_ts, "last_run_availability_time": init_ts}).encode(),
    )
    payload_ok = {"hourly": {"time": ["2026-12-28T00:00"], "cape_member01": [250.0]}}
    srv.registrar(
        "/v1/ensemble?latitude=-19.5000&longitude=-43.5000&models=gem_global&hourly=cape&forecast_days=7&timezone=GMT",
        json.dumps(payload_ok).encode(),
        "application/json",
    )
    srv.registrar(
        "/v1/ensemble?latitude=-25.0000&longitude=-49.0000&models=gem_global&hourly=cape&forecast_days=7&timezone=GMT",
        json.dumps(payload_ok).encode(),
        "application/json",
    )

    spec_leve = DefinicaoEnsembleApi("cmc_gem_geps", "gem_global", "cmc_gem_geps", ("cape",), 0.5, 361, 720, n_membros=21)
    pausas: list[float] = []

    async def _dormir(seg: float) -> None:
        pausas.append(seg)

    with srv:
        # 1 ponto público + 1 ponto calibração: testa pausa adaptativa automática entre escopos!
        r_ok = asyncio.run(
            coletar_modelo_ensemble_api(
                spec_leve,
                0,
                [PontoProducao("publico", -19.5, -43.5)],
                [PontoProducao("calibracao", -25.0, -49.0)],
                r2,
                url_ensemble_api=f"{srv.url_base}/v1/ensemble",
                url_base_s3=srv.url_base,
                tamanho_lote=1,
                pausa_entre_lotes_s=None,
                dormir=_dormir,
            )
        )
        assert r_ok["status"] == "ok"
        assert len(pausas) == 1
        assert abs(pausas[0] - calcular_pausa_segura_lote_s(spec_leve, 1, 7)) < 1e-6

        # Testa erro 429 diário propagado com motivo legível e sem vazar latitude/longitude
        srv.programar_respostas(
            "/v1/ensemble?latitude=-19.5000&longitude=-43.5000&models=gem_global&hourly=cape&forecast_days=7&timezone=GMT",
            [(429, b'{"error":true,"reason":"Daily API request limit exceeded."}', {})],
        )
        with pytest.raises(RuntimeError) as exc_info:
            asyncio.run(
                coletar_modelo_ensemble_api(
                    spec_leve,
                    0,
                    [PontoProducao("publico", -19.5, -43.5)],
                    [],
                    r2,
                    url_ensemble_api=f"{srv.url_base}/v1/ensemble",
                    url_base_s3=srv.url_base,
                    tamanho_lote=1,
                    pausa_entre_lotes_s=0.0,
                    dormir=_dormir,
                )
            )
        msg = str(exc_info.value)
        assert "HTTP 429" in msg
        assert "Daily API request limit exceeded" in msg
        assert "-19.5000" not in msg
