# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes de integração ponta a ponta do orquestrador de produção 30 min + CHIRPS append TAR."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import zarr
import zstandard as zstd

from aresta_pipelines.coletores.weathernext3_gcs import (
    INNER_X,
    INNER_Y,
    NX_INNER,
    SHARD_T,
    SHARD_X,
    SHARD_Y,
    indice_init_para_utc,
)
from aresta_pipelines.fakes.cliente_drive_fake import ClienteDriveFake
from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_arquivo_om_bytes,
    gerar_grib2_inpe_merge_bytes,
    gerar_indice_binarypb_bytes,
    gerar_netcdf_glm_bytes,
    gerar_shard_weathernext_zarr,
    gerar_xml_list_keys_s3,
)
from aresta_pipelines.producao.coletor_ensemble_api import DefinicaoEnsembleApi
from aresta_pipelines.producao.coletor_open_meteo_data_s3 import DefinicaoFonteDataS3
from aresta_pipelines.producao.coletor_weathernext3_producao import (
    deduplicar_celulas_weathernext_0p1,
)
from aresta_pipelines.producao.drive_tar_append import (
    anexar_entrada_tar_ustar,
    chave_indice_frio_r2,
)
from aresta_pipelines.producao.orquestrador_producao import (
    ConfiguracaoExecucaoProducao,
    executar_ciclo_producao,
)
from aresta_pipelines.producao.pontos_producao import PontoProducao
from aresta_pipelines.producao.r2_sigv4 import (
    CHAVE_ESTADO_COLETA_ESTENDIDA,
    calcular_sha256_hex,
    ler_json_r2,
    salvar_json_r2,
)


def _preparar_stores_dynamical(tmp_path: Path, agora: datetime) -> dict[str, zarr.Group]:
    t_init = int(datetime(2026, 12, 28, 0, 0, tzinfo=UTC).timestamp())
    # Ensemble IFS ENS
    g_ens = zarr.open_group(tmp_path / "ens.zarr", mode="w")
    ai = g_ens.create_array("init_time", data=np.array([t_init], dtype=np.int64), dimension_names=("init_time",))
    ai.attrs["units"] = "seconds since 1970-01-01"
    al = g_ens.create_array("lead_time", data=np.array([0, 3 * 3600], dtype=np.int64), dimension_names=("lead_time",))
    al.attrs["units"] = "seconds since 1970-01-01"
    g_ens.create_array("latitude", data=np.array([-19.25, -19.5, -22.75], dtype=np.float64), dimension_names=("latitude",))
    g_ens.create_array("longitude", data=np.array([-43.75, -43.5, -43.25], dtype=np.float64), dimension_names=("longitude",))
    g_ens.create_array(
        "precipitation_surface",
        data=np.full((1, 2, 2, 3, 3), 0.0005, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "temperature_2m",
        data=np.full((1, 2, 2, 3, 3), 23.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "dew_point_temperature_2m",
        data=np.full((1, 2, 2, 3, 3), 18.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "wind_u_10m",
        data=np.full((1, 2, 2, 3, 3), 3.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "wind_v_10m",
        data=np.full((1, 2, 2, 3, 3), 4.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "wind_gust_10m",
        data=np.full((1, 2, 2, 3, 3), 10.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "total_cloud_cover_atmosphere",
        data=np.full((1, 2, 2, 3, 3), 65.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "downward_short_wave_radiation_flux_surface",
        data=np.full((1, 2, 2, 3, 3), 420.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_ens.create_array(
        "pressure_reduced_to_mean_sea_level",
        data=np.full((1, 2, 2, 3, 3), 101325.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )

    # IMERG Late (hoje 00Z + 00:30Z seco para exercitar qualidade_imerg e quadros)
    g_im = zarr.open_group(tmp_path / "im.zarr", mode="w")
    at = g_im.create_array(
        "time",
        data=np.array([t_init, t_init + 1800], dtype=np.int64),
        dimension_names=("time",),
    )
    at.attrs["units"] = "seconds since 1970-01-01"
    g_im.create_array("latitude", data=np.array([-19.5], dtype=np.float64), dimension_names=("latitude",))
    g_im.create_array("longitude", data=np.array([-43.5], dtype=np.float64), dimension_names=("longitude",))
    g_im.create_array(
        "precipitation_surface",
        data=np.array([[[0.001]], [[0.0]]], dtype=np.float32),
        dimension_names=("time", "latitude", "longitude"),
    )
    g_im.create_array(
        "precipitation_quality_index_surface",
        data=np.array([[[0.85]], [[0.90]]], dtype=np.float32),
        dimension_names=("time", "latitude", "longitude"),
    )

    # CHIRPS Preliminary (dia fechado D-5 = 2026-12-23)
    g_ch = zarr.open_group(tmp_path / "ch.zarr", mode="w")
    d_ch = (date(2026, 12, 23) - date(1970, 1, 1)).days
    atc = g_ch.create_array("time", data=np.array([d_ch], dtype=np.int64), dimension_names=("time",))
    atc.attrs["units"] = "days since 1970-01-01"
    g_ch.create_array("latitude", data=np.array([-19.5], dtype=np.float64), dimension_names=("latitude",))
    g_ch.create_array("longitude", data=np.array([-43.5], dtype=np.float64), dimension_names=("longitude",))
    g_ch.create_array("precipitation_surface", data=np.full((1, 1, 1), 5.0 / 86400.0, dtype=np.float32), dimension_names=("time", "latitude", "longitude"))

    return {"ens": g_ens, "imerg": g_im, "chirps": g_ch}


def test_executar_ciclo_producao_completo_e_idempotente_com_append_tar_chirps(tmp_path: Path):
    agora = datetime(2026, 12, 28, 12, 30, tzinfo=UTC)
    stores = _preparar_stores_dynamical(tmp_path, agora)
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    drive = ClienteDriveFake("raiz")

    # Picos públicos + calibração Supabase
    srv.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([("cipo", "Cipó", "S", "MG", -19.5, -43.5)]))
    srv.registrar(
        "/rest/v1/pontos_calibracao_privados?select=latitude,longitude&ativo=eq.true&limit=2000",
        json.dumps([{"latitude": -22.75, "longitude": -43.25}]).encode(),
        "application/json",
    )

    # Open-Meteo S3 data/
    dt_s, ctl = 3600, 4
    init_ts = int(datetime(2026, 12, 28, 12, 0, tzinfo=UTC).timestamp())
    c_idx = init_ts // (dt_s * ctl)
    meta = {
        "temporal_resolution_seconds": dt_s,
        "chunk_time_length": ctl,
        "last_run_initialisation_time": init_ts,
        "last_run_availability_time": init_ts + 1800,
        "data_end_time": init_ts + 2 * dt_s,
    }
    srv.registrar("/data/m_s3/static/meta.json", json.dumps(meta).encode())
    srv.registrar(
        f"/data/m_s3/temperature_2m/chunk_{c_idx}.om",
        gerar_arquivo_om_bytes(np.full((4, 8, ctl), 21.0, dtype=np.float32), chunks=[1, 8, ctl]),
    )

    # Ensemble API (via proxy)
    srv.registrar("/data/m_ens_meta/static/meta.json", json.dumps(meta).encode())
    payload_ens = {
        "hourly": {
            "time": ["2026-12-28T12:00"],
            "precipitation_member01": [1.0],
        }
    }
    srv.registrar(
        "/v1/ensemble?latitude=-19.5000&longitude=-43.5000&models=gem_global&hourly=precipitation&forecast_days=7&timezone=GMT",
        json.dumps(payload_ens).encode(),
    )
    srv.registrar(
        "/v1/ensemble?latitude=-23.0000&longitude=-43.0000&models=gem_global&hourly=precipitation&forecast_days=7&timezone=GMT",
        json.dumps(payload_ens).encode(),
    )

    # GOES-19 GLM (dia 2026-12-28 = doy 362, horas 10/11/12)
    chave_glm = "GLM-L2-LCFA/2026/362/12/OR_GLM-L2-LCFA_G19_s20263621200000.nc"
    for h in (10, 11, 12):
        chaves_h = [chave_glm] if h == 12 else []
        srv.registrar(
            f"/glm/?list-type=2&prefix=GLM-L2-LCFA/2026/362/{h:02d}/&max-keys=1000",
            gerar_xml_list_keys_s3(chaves_h),
        )
    prod_s = float(
        int(datetime(2026, 12, 28, 12, 0, tzinfo=UTC).timestamp())
        - int(datetime(2000, 1, 1, 12, 0, tzinfo=UTC).timestamp())
    )
    srv.registrar(f"/glm/{chave_glm}", gerar_netcdf_glm_bytes(prod_s, [(-19.5, -43.5, 6000, 100, 20, 0)]))

    # INPE MERGE (hora 12Z presente, demais 404)
    srv.registrar(
        "/merge/2026/12/28/MERGE_CPTEC_2026122812.grib2",
        gerar_grib2_inpe_merge_bytes(
            np.array([[0.0, 2.5]], dtype=np.float64), lat_ini=-19.55, lon_ini_360=316.45, dia=28, hora=12
        ),
    )

    # ECMWF GCS MUCAPE (passo 168h sentinela disponível no ciclo 12Z)
    m_ec = gerar_grib2_inpe_merge_bytes(
        np.full((9, 9), 700.0, dtype=np.float64), lat_ini=-23.0, lon_ini_360=-45.0, passo=0.5
    )
    idx_ec = json.dumps({"param": "mucape", "type": "pf", "number": "1", "_offset": 0, "_length": len(m_ec)}).encode("utf-8")
    srv.registrar("/20261228/12z/ifs/0p25/enfo/20261228120000-168h-enfo-ef.grib2", m_ec)
    srv.registrar("/20261228/12z/ifs/0p25/enfo/20261228120000-168h-enfo-ef.index", idx_ec, "text/plain")

    # WeatherNext 3 GCS Zarr v3 (rodada horária 11Z pronta com 48h)
    dt_wn = datetime(2026, 12, 28, 11, 0, tzinfo=UTC)
    idx_wn = indice_init_para_utc(dt_wn)
    proc_wn = np.zeros(idx_wn + 4, dtype=bool)
    ml_wn = np.zeros(idx_wn + 4, dtype="<i8")
    proc_wn[idx_wn] = True
    ml_wn[idx_wn] = 48
    srv.registrar("/wn3/is_processed/c/0", zstd.ZstdCompressor().compress(proc_wn.tobytes()))
    srv.registrar("/wn3/max_lead_hours/c/0", zstd.ZstdCompressor().compress(ml_wn.tobytes()))
    c_wn_pub, c_wn_cal = deduplicar_celulas_weathernext_0p1(
        [PontoProducao("publico", -19.5, -43.5)],
        [PontoProducao("calibracao", -22.75, -43.25)],
    )
    for c_wn in (*c_wn_pub, *c_wn_cal):
        sy, sx = c_wn.idx_y // SHARD_Y, c_wn.idx_x // SHARD_X
        ic_idx = ((c_wn.idx_y % SHARD_Y) // INNER_Y) * NX_INNER + ((c_wn.idx_x % SHARD_X) // INNER_X)
        srv.registrar(
            f"/wn3/temperature_2m_mean/c/{idx_wn}/0/{sy}/{sx}",
            gerar_shard_weathernext_zarr(
                {ic_idx: np.full((SHARD_T, INNER_Y, INNER_X), 296.15, dtype=np.float32)}
            ),
        )

    # Prepara dia 2026-12-23 já selado no Google Drive para exercitar append no .tar do CHIRPS!
    dia_ch = date(2026, 12, 23)
    tar_prev = anexar_entrada_tar_ustar(None, "v2/observacoes/pardig/ano=2026/mes=12/dia=23/p.json.gz", b"p")
    pasta_mes = drive.garantir_pasta("raiz", ["v2", "ano=2026", "mes=12"])
    mt = drive.enviar_ou_atualizar_arquivo(pasta_mes, "observacoes_2026-12-23.tar", "application/x-tar", tar_prev.bytes_tar, tar_prev.sha256)
    idx_ch = {
        "versao_schema": 2,
        "data_utc": "2026-12-23",
        "gerado_em": "2026-12-25T06:00:00Z",
        "pacotes": {
            "observacoes": {
                "drive_file_id": mt["id"],
                "nome_arquivo": "observacoes_2026-12-23.tar",
                "tamanho_bytes": tar_prev.tamanho_bytes,
                "sha256": tar_prev.sha256,
                "entradas": tar_prev.entradas,
            }
        },
    }
    salvar_json_r2(r2, chave_indice_frio_r2(dia_ch), idx_ch)
    b_idx = json.dumps(idx_ch).encode()
    drive.enviar_ou_atualizar_arquivo(pasta_mes, "indice_2026-12-23.json", "application/json", b_idx, calcular_sha256_hex(b_idx))

    def _abridor(url: str) -> zarr.Group:
        if "imerg" in url:
            return stores["imerg"]
        if "chirps" in url:
            return stores["chirps"]
        return stores["ens"]

    with srv:
        cfg = ConfiguracaoExecucaoProducao(
            cliente_r2=r2,
            cliente_drive=drive,
            pasta_raiz_drive_id="raiz",
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            supabase_url=srv.url_base,
            supabase_secret_key="sb_secret_orq_teste",
            url_openmeteo_s3=srv.url_base,
            url_ensemble_api=f"{srv.url_base}/v1/ensemble",
            token_ensemble_proxy="tok_vm",
            cf_access_client_id_ensemble_proxy="cid_orq",
            cf_access_client_secret_ensemble_proxy="csec_orq",
            url_goes19_s3=f"{srv.url_base}/glm",
            url_inpe_merge=f"{srv.url_base}/merge",
            url_aigefs_s3=srv.url_base,
            url_gefs_s3=srv.url_base,
            url_ecmwf_gcs=srv.url_base,
            url_ukmo_mogreps_s3=srv.url_base,
            url_weathernext3_gcs=f"{srv.url_base}/wn3",
            url_weathernext3_spatial_meta=f"{srv.url_base}/wn3_meta",
            provedor_token_weathernext3=lambda: "tok_wn3",
            variaveis_weathernext3=("temperature_2m_mean",),
            fontes_open_meteo_s3=(DefinicaoFonteDataS3("m_s3", "regular_wgs84", ("temperature_2m",), 45.0),),
            fontes_ensemble_api=(DefinicaoEnsembleApi("m_ens", "gem_global", "m_ens_meta", ("precipitation",), 0.5, 361, 720),),
            fontes_ensembles_open_data=("ecmwf_ifs025_ensemble_cape",),
            fontes_dynamical_ensembles=("ecmwf_ifs_ens",),
            incluir_weathernext3=True,
            incluir_chirps_prelim=True,
            pausa_ensemble_api_s=0.0,
            atraso_retry_s=0.01,
            agora=agora,
            abridor_zarr=_abridor,
        )
        res1 = asyncio.run(executar_ciclo_producao(cfg))
        # Também exercita ensemble Dynamical somente com pontos públicos (sem calibração)
        cfg_so_pub = ConfiguracaoExecucaoProducao(
            cliente_r2=ClienteR2Fake(),
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            incluir_open_meteo_s3=False,
            incluir_ensemble_api=False,
            incluir_ensembles_open_data=False,
            incluir_weathernext3=False,
            incluir_dynamical_ensembles=True,
            incluir_goes19_glm=False,
            incluir_inpe_merge=False,
            incluir_imerg_late=False,
            incluir_chirps_prelim=False,
            fontes_dynamical_ensembles=("ecmwf_ifs_ens",),
            agora=agora,
            abridor_zarr=_abridor,
        )
        assert asyncio.run(executar_ciclo_producao(cfg_so_pub))["dynamical_ensembles_chaves"] == {
            "ecmwf_ifs_ens": 1
        }

        # Segunda execução no mesmo instante: 100% idempotente (nenhum dado duplicado!)
        res2 = asyncio.run(executar_ciclo_producao(cfg))

    assert res1["erros"] == []
    assert res1["open_meteo_s3_publicados"] == ["m_s3"]
    assert res1["ensemble_api_publicados"] == ["m_ens"]
    assert res1["ensembles_open_data_publicados"] == ["ecmwf_ifs025_ensemble_cape"]
    assert res1["weathernext3_rodadas"] == ["2026-12-28T11:00:00Z"]
    assert res1["dynamical_ensembles_chaves"] == {"ecmwf_ifs_ens": 2}
    assert res1["goes19_glm_chaves"] == 1
    assert res1["inpe_merge_chaves"] == 1
    assert res1["imerg_late_dias"] == 1
    assert res1["chirps_prelim"][0]["status"] == "append_tar_drive"

    assert res2["open_meteo_s3_publicados"] == []
    assert res2["ensemble_api_publicados"] == []
    assert res2["ensembles_open_data_publicados"] == []
    assert res2["weathernext3_rodadas"] == []
    assert res2["dynamical_ensembles_chaves"] == {"ecmwf_ifs_ens": 0}
    assert res2["goes19_glm_chaves"] == 0
    assert res2["inpe_merge_chaves"] == 0
    assert res2["imerg_late_dias"] == 0
    assert res2["chirps_prelim"] == []
    assert ler_json_r2(r2, CHAVE_ESTADO_COLETA_ESTENDIDA) is not None

    hdrs_sb = [
        hdrs
        for path, hdrs in srv.cabecalhos_requisicoes
        if path.startswith("/rest/v1/pontos_calibracao_privados")
    ]
    assert hdrs_sb
    assert hdrs_sb[0].get("apikey") == "sb_secret_orq_teste"
    assert "authorization" not in hdrs_sb[0]

    hdrs_proxy = [
        hdrs for path, hdrs in srv.cabecalhos_requisicoes if path.startswith("/v1/ensemble")
    ]
    assert hdrs_proxy
    for h in hdrs_proxy:
        assert h.get("authorization") == "Bearer tok_vm"
        assert h.get("cf-access-client-id") == "cid_orq"
        assert h.get("cf-access-client-secret") == "csec_orq"


def test_executar_ciclo_producao_isola_falhas_por_fonte_e_trata_glm_vazio_e_sem_pontos(tmp_path: Path):
    agora = datetime(2026, 12, 28, 12, 30, tzinfo=UTC)
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    srv.registrar("/v4/indice.binarypb", b"")  # 0 picos -> exercita sem_pontos no dynamical!

    # Força erro 500 em todas as rotas de dados para testar isolamento Fail-Fast por fonte
    srv.programar_falhas("/data/m_err/static/meta.json", [500, 500, 500, 500, 500])
    srv.programar_falhas("/data/e_err/static/meta.json", [500, 500, 500, 500, 500])
    srv.programar_falhas("/merge/2026/12/28/MERGE_CPTEC_2026122812.grib2", [500, 500, 500, 500, 500])
    # GLM com 1 arquivo vazio (0 flashes no Brasil) -> exercita retorno sem blocos
    chave_vazia = "GLM-L2-LCFA/2026/362/12/OR_GLM-L2-LCFA_G19_vazio.nc"
    for h in (10, 11, 12):
        srv.registrar(
            f"/glm/?list-type=2&prefix=GLM-L2-LCFA/2026/362/{h:02d}/&max-keys=1000",
            gerar_xml_list_keys_s3([chave_vazia] if h == 12 else []),
        )
    srv.registrar(f"/glm/{chave_vazia}", gerar_netcdf_glm_bytes(0.0, []))

    stores = _preparar_stores_dynamical(tmp_path, agora)

    def _abridor_falha(url: str) -> zarr.Group:
        if "imerg" in url or "chirps" in url:
            raise RuntimeError("falha simulada zarr")
        return stores["ens"]

    with srv:
        cfg = ConfiguracaoExecucaoProducao(
            cliente_r2=r2,
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            url_openmeteo_s3=srv.url_base,
            url_ensemble_api=f"{srv.url_base}/v1/ensemble",
            url_goes19_s3=f"{srv.url_base}/glm",
            url_inpe_merge=f"{srv.url_base}/merge",
            fontes_open_meteo_s3=(DefinicaoFonteDataS3("m_err", "regular_wgs84", ("temperature_2m",), 1.0),),
            fontes_ensemble_api=(DefinicaoEnsembleApi("e_err", "gem_global", "e_err", ("cape",), 0.5, 361, 720),),
            fontes_ensembles_open_data=("fonte_invalida_od",),
            fontes_dynamical_ensembles=("ecmwf_ifs_ens",),
            incluir_weathernext3=True,
            incluir_chirps_prelim=True,
            atraso_retry_s=0.001,
            agora=agora,
            abridor_zarr=_abridor_falha,
        )
        res = asyncio.run(executar_ciclo_producao(cfg))

        # Também exercita erro no GLM e no Dynamical ensemble + modo somente_chirps (precisa_pontos=False)
        srv.programar_falhas("/glm/?list-type=2&prefix=GLM-L2-LCFA/2026/362/12/&max-keys=1000", [500, 500, 500, 500, 500])
        cfg2 = ConfiguracaoExecucaoProducao(
            cliente_r2=r2,
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            url_goes19_s3=f"{srv.url_base}/glm",
            incluir_open_meteo_s3=False,
            incluir_ensemble_api=False,
            incluir_ensembles_open_data=False,
            incluir_weathernext3=False,
            incluir_dynamical_ensembles=True,
            incluir_goes19_glm=True,
            incluir_inpe_merge=False,
            incluir_imerg_late=False,
            incluir_chirps_prelim=False,
            fontes_dynamical_ensembles=("ecmwf_ifs_ens",),
            atraso_retry_s=0.001,
            agora=agora,
            abridor_zarr=lambda _: (_ for _ in ()).throw(RuntimeError("erro ens")),
        )
        res2 = asyncio.run(executar_ciclo_producao(cfg2))

        # Exercita também modo apenas observação (precisa_pontos=False)
        cfg3 = ConfiguracaoExecucaoProducao(
            cliente_r2=r2,
            incluir_open_meteo_s3=False,
            incluir_ensemble_api=False,
            incluir_ensembles_open_data=False,
            incluir_weathernext3=False,
            incluir_dynamical_ensembles=False,
            incluir_goes19_glm=False,
            incluir_inpe_merge=False,
            incluir_imerg_late=False,
            incluir_chirps_prelim=False,
            agora=agora,
        )
        res3 = asyncio.run(executar_ciclo_producao(cfg3))

    assert res["goes19_glm_chaves"] == 0
    assert res["dynamical_ensembles_chaves"] == {"ecmwf_ifs_ens": 0}
    ctxs = {e["contexto"] for e in res["erros"]}
    assert {
        "open_meteo_s3:m_err",
        "ensemble_api:e_err",
        "open_data_ensemble:fonte_invalida_od",
        "weathernext_3",
        "inpe_merge",
        "imerg_late",
        "chirps_prelim",
    } <= ctxs
    ctxs2 = {e["contexto"] for e in res2["erros"]}
    assert {"dynamical:ecmwf_ifs_ens", "goes19_glm"} <= ctxs2
    assert res3["erros"] == []


def test_inpe_merge_lookback_inicial_12h_captura_quadros_com_atraso_de_publicacao():
    agora = datetime(2026, 12, 28, 12, 30, tzinfo=UTC)
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    # Simula latência real do CPTEC/INPE (~5 h): 08Z..12Z retornam 404, 07Z está publicado
    srv.registrar(
        "/merge/2026/12/28/MERGE_CPTEC_2026122807.grib2",
        gerar_grib2_inpe_merge_bytes(
            np.array([[1.2, 3.4]], dtype=np.float64),
            lat_ini=-19.55,
            lon_ini_360=316.45,
            dia=28,
            hora=7,
        ),
    )

    with srv:
        cfg = ConfiguracaoExecucaoProducao(
            cliente_r2=r2,
            url_inpe_merge=f"{srv.url_base}/merge",
            incluir_open_meteo_s3=False,
            incluir_ensemble_api=False,
            incluir_ensembles_open_data=False,
            incluir_weathernext3=False,
            incluir_dynamical_ensembles=False,
            incluir_goes19_glm=False,
            incluir_inpe_merge=True,
            incluir_imerg_late=False,
            incluir_chirps_prelim=False,
            atraso_retry_s=0.001,
            agora=agora,
        )
        res = asyncio.run(executar_ciclo_producao(cfg))

    assert res["erros"] == []
    assert res["inpe_merge_chaves"] == 1
    assert r2.baixar_objeto("v2/observacoes/inpe_merge/ano=2026/mes=12/dia=28/merge_2026122807Z.parquet") is not None
    estado = ler_json_r2(r2, CHAVE_ESTADO_COLETA_ESTENDIDA)
    assert estado is not None
    assert estado["ultimo_ts_inpe_merge"] == int(datetime(2026, 12, 28, 7, 0, tzinfo=UTC).timestamp())


def test_paridade_colunas_dynamical_imerg_e_merge_fora_de_ordem(tmp_path: Path):
    agora = datetime(2026, 12, 28, 12, 30, tzinfo=UTC)
    t_init = int(datetime(2026, 12, 28, 0, 0, tzinfo=UTC).timestamp())
    stores = _preparar_stores_dynamical(tmp_path, agora)

    # GEFS com relative_humidity_2m e wind_gust_surface (paridade completa)
    g_gefs = zarr.open_group(tmp_path / "gefs.zarr", mode="w")
    ai = g_gefs.create_array("init_time", data=np.array([t_init], dtype=np.int64), dimension_names=("init_time",))
    ai.attrs["units"] = "seconds since 1970-01-01"
    al = g_gefs.create_array("lead_time", data=np.array([0, 3 * 3600], dtype=np.int64), dimension_names=("lead_time",))
    al.attrs["units"] = "seconds since 1970-01-01"
    g_gefs.create_array("latitude", data=np.array([-19.5], dtype=np.float64), dimension_names=("latitude",))
    g_gefs.create_array("longitude", data=np.array([-43.5], dtype=np.float64), dimension_names=("longitude",))
    g_gefs.create_array(
        "relative_humidity_2m",
        data=np.full((1, 2, 2, 1, 1), 78.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )
    g_gefs.create_array(
        "wind_gust_surface",
        data=np.full((1, 2, 2, 1, 1), 8.0, dtype=np.float32),
        dimension_names=("init_time", "lead_time", "ensemble_member", "latitude", "longitude"),
    )

    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    srv.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([("cipo", "Cipó", "S", "MG", -19.5, -43.5)]))
    # Tick 1: MERGE 10Z já existe, mas 09Z ainda retorna 404 (publicação fora de ordem)
    srv.registrar(
        "/merge/2026/12/28/MERGE_CPTEC_2026122810.grib2",
        gerar_grib2_inpe_merge_bytes(
            np.array([[1.0]], dtype=np.float64), lat_ini=-19.55, lon_ini_360=316.45, dia=28, hora=10
        ),
    )

    def _abridor(url: str) -> zarr.Group:
        if "imerg" in url:
            return stores["imerg"]
        if "gefs" in url:
            return g_gefs
        return stores["ens"]

    with srv:
        cfg = ConfiguracaoExecucaoProducao(
            cliente_r2=r2,
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            url_inpe_merge=f"{srv.url_base}/merge",
            incluir_open_meteo_s3=False,
            incluir_ensemble_api=False,
            incluir_ensembles_open_data=False,
            incluir_weathernext3=False,
            incluir_dynamical_ensembles=True,
            incluir_goes19_glm=False,
            incluir_inpe_merge=True,
            incluir_imerg_late=True,
            incluir_chirps_prelim=False,
            fontes_dynamical_ensembles=("ecmwf_ifs_ens", "noaa_gefs"),
            atraso_retry_s=0.001,
            agora=agora,
            abridor_zarr=_abridor,
        )
        res1 = asyncio.run(executar_ciclo_producao(cfg))

        # Tick 2: MERGE 09Z chega atrasado (deve ser coletado mesmo com 10Z já coletado!)
        srv.registrar(
            "/merge/2026/12/28/MERGE_CPTEC_2026122809.grib2",
            gerar_grib2_inpe_merge_bytes(
                np.array([[2.5]], dtype=np.float64), lat_ini=-19.55, lon_ini_360=316.45, dia=28, hora=9
            ),
        )
        res2 = asyncio.run(executar_ciclo_producao(cfg))

    assert res1["erros"] == []
    assert res2["erros"] == []

    # 1. Dynamical IFS-ENS deve preservar TODAS as colunas do backfill + metadados R2 v2
    raw_ifs = r2.baixar_objeto("v2/previsoes/dynamical/ano=2026/mes=12/dia=28/ecmwf_ifs_ens_20261228T000000Z.parquet")
    assert raw_ifs is not None
    df_ifs = pl.read_parquet(io.BytesIO(raw_ifs))
    esperadas_ifs = {
        "reference_time_utc",
        "created_at_utc",
        "valid_time_utc",
        "lead_hours",
        "celula_id",
        "latitude",
        "longitude",
        "chuva_mm",
        "chuva_spread_mm",
        "chuva_p10_mm",
        "chuva_p25_mm",
        "chuva_p50_mm",
        "chuva_p75_mm",
        "chuva_p90_mm",
        "prob_chuva_0p2mm",
        "prob_chuva_2mm",
        "prob_chuva_10mm",
        "chuva_membros_mm",
        "temp_c",
        "temp_spread_c",
        "temp_p10_c",
        "temp_p50_c",
        "temp_p90_c",
        "ponto_orvalho_c",
        "ponto_orvalho_spread_c",
        "vento_u_ms",
        "vento_v_ms",
        "vento_kmh",
        "vento_p90_kmh",
        "vento_dir_graus",
        "rajada_kmh",
        "rajada_p90_kmh",
        "cobertura_nuvens_pct",
        "radiacao_solar_wm2",
        "pressao_nivel_mar_hpa",
    }
    assert esperadas_ifs <= set(df_ifs.columns)
    assert np.isclose(df_ifs["ponto_orvalho_c"][0], 18.0)
    assert np.isclose(df_ifs["vento_kmh"][0], 18.0)
    assert np.isclose(df_ifs["rajada_p90_kmh"][0], 36.0)
    assert np.isclose(df_ifs["cobertura_nuvens_pct"][0], 65.0)
    assert np.isclose(df_ifs["radiacao_solar_wm2"][0], 420.0)
    assert np.isclose(df_ifs["pressao_nivel_mar_hpa"][0], 1013.25)

    # 2. Dynamical GEFS deve preservar umidade_relativa_pct e rajada (wind_gust_surface)
    raw_gefs = r2.baixar_objeto("v2/previsoes/dynamical/ano=2026/mes=12/dia=28/noaa_gefs_20261228T000000Z.parquet")
    assert raw_gefs is not None
    df_gefs = pl.read_parquet(io.BytesIO(raw_gefs))
    assert {"umidade_relativa_pct", "umidade_relativa_spread_pct", "rajada_kmh", "rajada_p90_kmh"} <= set(df_gefs.columns)
    assert np.isclose(df_gefs["umidade_relativa_pct"][0], 78.0)
    assert np.isclose(df_gefs["rajada_kmh"][0], 28.8)

    # 3. IMERG Late deve preservar qualidade_imerg E publicar catálogo de quadros (incluindo quadro seco 00:30Z)
    raw_im = r2.baixar_objeto("v2/observacoes/imerg_late/ano=2026/mes=12/dia=28/imerg_20261228T123000Z.parquet")
    raw_im_q = r2.baixar_objeto("v2/observacoes/imerg_late/ano=2026/mes=12/dia=28/imerg_quadros_20261228T123000Z.parquet")
    assert raw_im is not None
    assert raw_im_q is not None
    df_im = pl.read_parquet(io.BytesIO(raw_im))
    assert "qualidade_imerg" in df_im.columns
    assert np.isclose(df_im["qualidade_imerg"][0], 0.85)
    df_im_q = pl.read_parquet(io.BytesIO(raw_im_q))
    assert df_im_q.height == 2
    assert df_im_q["celulas_com_chuva"].to_list() == [1, 0]

    # 4. INPE MERGE deve coletar a hora 09Z atrasada no tick 2 sem perdê-la
    assert res1["inpe_merge_chaves"] == 1
    assert res2["inpe_merge_chaves"] == 1
    assert r2.baixar_objeto("v2/observacoes/inpe_merge/ano=2026/mes=12/dia=28/merge_2026122809Z.parquet") is not None


def test_inpe_merge_nao_faz_requisicao_quando_janela_12h_ja_esta_coberta():
    agora = datetime(2026, 12, 28, 12, 30, tzinfo=UTC)
    r2 = ClienteR2Fake()
    salvar_json_r2(
        r2,
        CHAVE_ESTADO_COLETA_ESTENDIDA,
        {
            "versao_schema": 1,
            "ultimo_ts_inpe_merge": int(datetime(2026, 12, 28, 12, 0, tzinfo=UTC).timestamp()),
            "horas_coletadas_inpe_merge": [],
        },
    )
    srv = ServidorHttpFake()
    with srv:
        cfg = ConfiguracaoExecucaoProducao(
            cliente_r2=r2,
            url_inpe_merge=f"{srv.url_base}/merge",
            incluir_open_meteo_s3=False,
            incluir_ensemble_api=False,
            incluir_ensembles_open_data=False,
            incluir_weathernext3=False,
            incluir_dynamical_ensembles=False,
            incluir_goes19_glm=False,
            incluir_inpe_merge=True,
            incluir_imerg_late=False,
            incluir_chirps_prelim=False,
            atraso_retry_s=0.001,
            agora=agora,
        )
        res = asyncio.run(executar_ciclo_producao(cfg))
    assert res["erros"] == []
    assert res["inpe_merge_chaves"] == 0
    assert srv.cabecalhos_requisicoes == []


def test_imerg_late_dia_totalmente_seco_preserva_schema_qualidade_e_quadros(tmp_path: Path):
    agora = datetime(2026, 12, 28, 12, 30, tzinfo=UTC)
    t_init = int(datetime(2026, 12, 28, 0, 0, tzinfo=UTC).timestamp())
    g_im = zarr.open_group(tmp_path / "im_seco.zarr", mode="w")
    at = g_im.create_array("time", data=np.array([t_init], dtype=np.int64), dimension_names=("time",))
    at.attrs["units"] = "seconds since 1970-01-01"
    g_im.create_array("latitude", data=np.array([-19.5], dtype=np.float64), dimension_names=("latitude",))
    g_im.create_array("longitude", data=np.array([-43.5], dtype=np.float64), dimension_names=("longitude",))
    g_im.create_array("precipitation_surface", data=np.zeros((1, 1, 1), dtype=np.float32), dimension_names=("time", "latitude", "longitude"))
    g_im.create_array("precipitation_quality_index_surface", data=np.ones((1, 1, 1), dtype=np.float32), dimension_names=("time", "latitude", "longitude"))

    r2 = ClienteR2Fake()
    cfg = ConfiguracaoExecucaoProducao(
        cliente_r2=r2,
        incluir_open_meteo_s3=False,
        incluir_ensemble_api=False,
        incluir_ensembles_open_data=False,
        incluir_weathernext3=False,
        incluir_dynamical_ensembles=False,
        incluir_goes19_glm=False,
        incluir_inpe_merge=False,
        incluir_imerg_late=True,
        incluir_chirps_prelim=False,
        agora=agora,
        abridor_zarr=lambda _: g_im,
    )
    res = asyncio.run(executar_ciclo_producao(cfg))
    assert res["erros"] == []
    raw_im = r2.baixar_objeto("v2/observacoes/imerg_late/ano=2026/mes=12/dia=28/imerg_20261228T123000Z.parquet")
    assert raw_im is not None
    df_im = pl.read_parquet(io.BytesIO(raw_im))
    assert df_im.height == 0
    assert "qualidade_imerg" in df_im.columns
    raw_q = r2.baixar_objeto("v2/observacoes/imerg_late/ano=2026/mes=12/dia=28/imerg_quadros_20261228T123000Z.parquet")
    assert raw_q is not None
    assert pl.read_parquet(io.BytesIO(raw_q))["celulas_com_chuva"].to_list() == [0]
