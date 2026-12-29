# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD, zero mocks) do coletor contínuo NOAA GOES-19 ABI."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import pytest

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_indice_binarypb_bytes,
    gerar_xml_list_keys_s3,
)
from aresta_pipelines.producao.coletor_goes19_abi import (
    ConfiguracaoColetaAbi,
    abi_yx_para_latlon,
    deduplicar_pontos_abi,
    executar_ciclo_goes19_abi,
    extrair_metricas_c13_netcdf,
    extrair_metricas_produto_auxiliar_netcdf,
    extrair_tempos_chave_goes,
    latlon_para_abi_yx,
)
from aresta_pipelines.producao.pontos_producao import PontoProducao
from aresta_pipelines.producao.r2_sigv4 import CHAVE_ESTADO_COLETA_ABI, ler_json_r2


def _atributos_projecao_goes19(sweep: str = "x") -> dict[str, object]:
    return {
        "perspective_point_height": 35786023.0,
        "semi_major_axis": 6378137.0,
        "semi_minor_axis": 6356752.31414,
        "longitude_of_projection_origin": -75.0,
        "sweep_angle_axis": sweep,
    }


def _gerar_netcdf_abi_real(
    variavel: str,
    lat_centro: float,
    lon_centro: float,
    valor_centro: float,
    valor_fundo: float,
    *,
    ny: int = 31,
    nx: int = 31,
    passo_rad: float = 5.6e-5,
    unsigned_i16: bool = True,
    scale_factor: float = 0.05,
    add_offset: float = 100.0,
    dqf_centro: int = 0,
    fill_tudo: bool = False,
    incluir_dqf: bool = True,
) -> bytes:
    """Gera um NetCDF4/HDF5 real fiel aos produtos `ABI-L2-CMIPF/ACHAF/DSRF` da NOAA."""
    proj = _atributos_projecao_goes19("x")
    yc, xc = latlon_para_abi_yx(np.array([lat_centro]), np.array([lon_centro]), proj)
    cy, cx = float(yc[0]), float(xc[0])
    meio_y, meio_x = ny // 2, nx // 2
    y_rad = cy - (np.arange(ny, dtype=np.float64) - meio_y) * passo_rad
    x_rad = cx + (np.arange(nx, dtype=np.float64) - meio_x) * passo_rad

    grade = np.full((ny, nx), valor_fundo, dtype=np.float64)
    grade[meio_y, meio_x] = valor_centro
    quant = np.clip(np.rint((grade - add_offset) / scale_factor), 0, 65534).astype(np.uint16)
    if fill_tudo:
        quant[:, :] = 65535

    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        ds_proj = f.create_dataset("goes_imager_projection", data=np.int32(0))
        for k, v in proj.items():
            ds_proj.attrs[k] = v

        ds_y = f.create_dataset("y", data=np.arange(ny, dtype=np.int16))
        ds_y.attrs["scale_factor"] = np.float64(-passo_rad)
        ds_y.attrs["add_offset"] = np.float64(y_rad[0])

        ds_x = f.create_dataset("x", data=np.arange(nx, dtype=np.int16))
        ds_x.attrs["scale_factor"] = np.float64(passo_rad)
        ds_x.attrs["add_offset"] = np.float64(x_rad[0])

        if unsigned_i16:
            ds_v = f.create_dataset(variavel, data=quant.view(np.int16), chunks=(ny, nx))
            ds_v.attrs["_Unsigned"] = b"true"
            ds_v.attrs["_FillValue"] = np.array([-1], dtype=np.int16)
        else:
            ds_v = f.create_dataset(variavel, data=quant, chunks=(ny, nx))
            ds_v.attrs["_FillValue"] = np.array([65535], dtype=np.uint16)
        ds_v.attrs["scale_factor"] = np.float64(scale_factor)
        ds_v.attrs["add_offset"] = np.float64(add_offset)

        if incluir_dqf:
            dqf = np.zeros((ny, nx), dtype=np.uint8)
            dqf[meio_y, meio_x] = dqf_centro
            f.create_dataset("DQF", data=dqf, chunks=(ny, nx))
    return buf.getvalue()


def test_projecao_geostacionaria_roundtrip_sweep_x_e_y_e_parser_tempos():
    lats = np.array([-19.9167, -22.9068, -3.1190])
    lons = np.array([-43.9345, -43.1729, -60.0217])
    proj_x = _atributos_projecao_goes19("x")
    y, x = latlon_para_abi_yx(lats, lons, proj_x)
    lat_rt, lon_rt = abi_yx_para_latlon(y, x, proj_x)
    assert float(np.max(np.abs(lat_rt - lats))) < 1e-9
    assert float(np.max(np.abs(lon_rt - lons))) < 1e-9

    # Ponto atrás do limbo terrestre produz NaN
    y_inv, x_inv = latlon_para_abi_yx(np.array([0.0]), np.array([105.0]), proj_x)
    assert np.isnan(y_inv[0]) and np.isnan(x_inv[0])

    # Sweep y também suportado
    proj_y = _atributos_projecao_goes19("y")
    yy, xy = latlon_para_abi_yx(lats[:1], lons[:1], proj_y)
    assert np.isfinite(yy[0]) and np.isfinite(xy[0])

    # Parser de timestamps NOAA (DOY 363 = 2026-12-29)
    chave = (
        "ABI-L2-CMIPF/2026/363/15/"
        "OR_ABI-L2-CMIPF-M6C13_G19_s20263631510211_e20263631519531_c20263631519591.nc"
    )
    ini, fim, criado = extrair_tempos_chave_goes(chave)
    assert ini == datetime(2026, 12, 29, 15, 10, 21, 100_000, tzinfo=UTC)
    assert fim == datetime(2026, 12, 29, 15, 19, 53, 100_000, tzinfo=UTC)
    assert criado == datetime(2026, 12, 29, 15, 19, 59, 100_000, tzinfo=UTC)

    with pytest.raises(ValueError, match="Timestamp GOES"):
        extrair_tempos_chave_goes("chave_invalida.nc")


def test_deduplicacao_e_extracao_c13_achaf_dsrf_com_mascara_dqf_e_fill():
    p_pub = PontoProducao("publico", -19.9167, -43.9345)
    p_cal_dup = PontoProducao("calibracao", -19.9167, -43.9345)
    p_cal_novo = PontoProducao("calibracao", -22.9068, -43.1729)
    pub, cal = deduplicar_pontos_abi([p_pub, p_pub], [p_cal_dup, p_cal_novo])
    assert len(pub) == 1
    assert len(cal) == 1
    assert cal[0].latitude == -22.9068

    # C13 com topo muito frio no centro (205 K = -68 °C) e fundo 285 K
    nc_c13 = _gerar_netcdf_abi_real(
        "CMI", -19.9167, -43.9345, valor_centro=205.0, valor_fundo=285.0, unsigned_i16=True
    )
    m_c13 = extrair_metricas_c13_netcdf(nc_c13, [p_pub])
    assert abs(float(m_c13["tb_c13_ponto_k"][0]) - 205.0) < 0.1
    assert abs(float(m_c13["tb_c13_min_15km_k"][0]) - 205.0) < 0.1
    assert float(m_c13["frac_nuvem_fria_m40c_25km"][0]) > 0.0
    assert float(m_c13["frac_nuvem_fria_m60c_25km"][0]) > 0.0

    # Todos os pixels com FillValue -> NaN determinístico (sem erro)
    nc_fill = _gerar_netcdf_abi_real(
        "CMI", -19.9167, -43.9345, valor_centro=205.0, valor_fundo=285.0, fill_tudo=True, incluir_dqf=False
    )
    m_fill = extrair_metricas_c13_netcdf(nc_fill, [p_pub])
    assert np.isnan(m_fill["tb_c13_min_15km_k"][0])
    assert np.isnan(m_fill["tb_c13_min_25km_k"][0])

    # ACHAF (uint16 sem _Unsigned) com agregação máxima e DSRF com agregação média
    nc_achaf = _gerar_netcdf_abi_real(
        "HT",
        -19.9167,
        -43.9345,
        valor_centro=14500.0,
        valor_fundo=4000.0,
        passo_rad=2.8e-4,
        unsigned_i16=False,
        scale_factor=0.3,
        add_offset=0.0,
    )
    ht_ponto, ht_max = extrair_metricas_produto_auxiliar_netcdf(nc_achaf, "HT", [p_pub], 25.0, "max")
    assert abs(float(ht_ponto[0]) - 14500.0) < 1.0
    assert abs(float(ht_max[0]) - 14500.0) < 1.0

    nc_dsrf = _gerar_netcdf_abi_real(
        "DSR",
        -19.9167,
        -43.9345,
        valor_centro=820.0,
        valor_fundo=780.0,
        unsigned_i16=False,
        scale_factor=0.02,
        add_offset=0.0,
    )
    dsr_ponto, dsr_med = extrair_metricas_produto_auxiliar_netcdf(nc_dsrf, "DSR", [p_pub], 15.0, "mean")
    assert abs(float(dsr_ponto[0]) - 820.0) < 0.2
    assert 779.0 < float(dsr_med[0]) < 820.0

    # Ponto fora do recorte da grade -> NaN
    p_longe = PontoProducao("publico", 0.0, 105.0)
    ht_f, ht_fm = extrair_metricas_produto_auxiliar_netcdf(nc_achaf, "HT", [p_longe], 25.0, "max")
    assert np.isnan(ht_f[0]) and np.isnan(ht_fm[0])


def test_executar_ciclo_goes19_abi_ponta_a_ponta_com_resfriamento_isolamento_e_idempotencia(tmp_path: Path):
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()

    # 1 pico público (-19.92, -43.93) + 1 ponto de calibração distinto (-19.98, -43.90)
    srv.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([("cipo", "Cipó", "S", "MG", -19.92, -43.93)]))
    srv.registrar(
        "/rest/v1/pontos_calibracao_privados?select=latitude,longitude&ativo=eq.true&limit=2000",
        json.dumps([{"latitude": -19.92, "longitude": -43.93}, {"latitude": -19.98, "longitude": -43.90}]).encode(),
        "application/json",
    )

    # 2 scans consecutivos (15:00 e 15:10 UTC, DOY 363 = 2026-12-29), agora = 15:38 UTC
    k_c13_0 = "ABI-L2-CMIPF/2026/363/15/OR_ABI-L2-CMIPF-M6C13_G19_s20263631500211_e20263631509531_c20263631509591.nc"
    k_c13_1 = "ABI-L2-CMIPF/2026/363/15/OR_ABI-L2-CMIPF-M6C13_G19_s20263631510211_e20263631519531_c20263631519591.nc"
    k_c13_futuro = "ABI-L2-CMIPF/2026/363/15/OR_ABI-L2-CMIPF-M6C13_G19_s20263631530211_e20263631539531_c20263631539591.nc"
    k_achaf_1 = "ABI-L2-ACHAF/2026/363/15/OR_ABI-L2-ACHAF-M6_G19_s20263631510211_e20263631519520_c20263631522205.nc"
    k_dsrf_1 = "ABI-L2-DSRF/2026/363/15/OR_ABI-L2-DSRF-M6_G19_s20263631510211_e20263631519520_c20263631527109.nc"

    # Listagens S3 para horas 13, 14, 15 (lookback 2h)
    for h in (13, 14):
        srv.registrar(f"/?list-type=2&prefix=ABI-L2-CMIPF/2026/363/{h:02d}/&max-keys=1000", gerar_xml_list_keys_s3([]), "application/xml")
        srv.registrar(f"/?list-type=2&prefix=ABI-L2-ACHAF/2026/363/{h:02d}/&max-keys=1000", gerar_xml_list_keys_s3([]), "application/xml")
        srv.registrar(f"/?list-type=2&prefix=ABI-L2-DSRF/2026/363/{h:02d}/&max-keys=1000", gerar_xml_list_keys_s3([]), "application/xml")
    srv.registrar(
        "/?list-type=2&prefix=ABI-L2-CMIPF/2026/363/15/&max-keys=1000",
        gerar_xml_list_keys_s3([k_c13_0, k_c13_1, k_c13_futuro]),
        "application/xml",
    )
    srv.registrar(
        "/?list-type=2&prefix=ABI-L2-ACHAF/2026/363/15/&max-keys=1000",
        gerar_xml_list_keys_s3([k_achaf_1]),
        "application/xml",
    )
    srv.registrar(
        "/?list-type=2&prefix=ABI-L2-DSRF/2026/363/15/&max-keys=1000",
        gerar_xml_list_keys_s3([k_dsrf_1]),
        "application/xml",
    )

    # Resfriamento forte de -18 K entre 15:00 (250 K) e 15:10 (232 K)
    srv.registrar(f"/{k_c13_0}", _gerar_netcdf_abi_real("CMI", -19.92, -43.93, 250.0, 260.0))
    srv.registrar(f"/{k_c13_1}", _gerar_netcdf_abi_real("CMI", -19.92, -43.93, 232.0, 260.0))
    srv.registrar(
        f"/{k_achaf_1}",
        _gerar_netcdf_abi_real("HT", -19.92, -43.93, 12000.0, 3000.0, passo_rad=2.8e-4, unsigned_i16=False, scale_factor=0.3, add_offset=0.0),
    )
    srv.registrar(
        f"/{k_dsrf_1}",
        _gerar_netcdf_abi_real("DSR", -19.92, -43.93, 650.0, 640.0, unsigned_i16=False, scale_factor=0.02, add_offset=0.0),
    )

    agora = datetime(2026, 12, 29, 15, 38, tzinfo=UTC)
    with srv:
        cfg = ConfiguracaoColetaAbi(
            cliente_r2=r2,
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            supabase_url=srv.url_base,
            supabase_secret_key="sb_secret_fake",
            url_goes19_s3=srv.url_base,
            atraso_retry_s=0.01,
            agora=agora,
        )
        res1 = asyncio.run(executar_ciclo_goes19_abi(cfg))
        # Segunda execução imediata sem scans novos -> idempotente
        res2 = asyncio.run(executar_ciclo_goes19_abi(cfg))

        # Terceira execução às 15:50 UTC pega o scan 15:30 usando 15:10 como referência (20 min -> sem taxa 10m)
        # e um novo scan 15:20 (10 min após 15:10 -> calcula taxa usando ponteiro anterior!)
        k_c13_2 = "ABI-L2-CMIPF/2026/363/15/OR_ABI-L2-CMIPF-M6C13_G19_s20263631520211_e20263631529531_c20263631529591.nc"
        srv.registrar(f"/{k_c13_2}", _gerar_netcdf_abi_real("CMI", -19.92, -43.93, 212.0, 260.0))
        srv.registrar(
            "/?list-type=2&prefix=ABI-L2-CMIPF/2026/363/15/&max-keys=1000",
            gerar_xml_list_keys_s3([k_c13_0, k_c13_1, k_c13_2]),
            "application/xml",
        )
        cfg3 = ConfiguracaoColetaAbi(
            cliente_r2=r2,
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            supabase_url=srv.url_base,
            supabase_secret_key="sb_secret_fake",
            url_goes19_s3=srv.url_base,
            atraso_retry_s=0.01,
            agora=datetime(2026, 12, 29, 15, 42, tzinfo=UTC),
            incluir_achaf=False,
            incluir_dsrf=False,
        )
        res3 = asyncio.run(executar_ciclo_goes19_abi(cfg3))

    assert res1["status"] == "ok"
    assert res1["scans_novos"] == 2
    assert res2["status"] == "sem_scans_novos"
    assert res3["status"] == "ok"
    assert res3["scans_novos"] == 1

    # Isolamento estrito publico vs calibracao no R2
    chaves_pub = r2.listar_chaves("v2/observacoes/goes19_abi/")
    chaves_cal = r2.listar_chaves("v2/calibracao/observacoes/goes19_abi/")
    assert len(chaves_pub) == 2
    assert len(chaves_cal) == 2

    df_pub1 = pl.read_parquet(io.BytesIO(r2.baixar_objeto(chaves_pub[0]) or b""))
    df_pub2 = pl.read_parquet(io.BytesIO(r2.baixar_objeto(chaves_pub[1]) or b""))
    assert df_pub1.height == 2
    # Scan 15:10 tem resfriamento de -18 K e ACHAF/DSRF preenchidos
    row1 = df_pub1.sort("scan_inicio_utc").row(1, named=True)
    assert abs(float(row1["taxa_resfriamento_10m_k"]) - (-18.0)) < 0.2
    assert abs(float(row1["altura_topo_nuvem_max_25km_m"]) - 12000.0) < 1.0
    assert abs(float(row1["radiacao_solar_wm2"]) - 650.0) < 0.2
    # Scan 15:20 usou 15:10 do ponteiro anterior e mediu resfriamento de -20 K (212 - 232)
    assert abs(float(df_pub2["taxa_resfriamento_10m_k"][0]) - (-20.0)) < 0.2

    estado = ler_json_r2(r2, CHAVE_ESTADO_COLETA_ABI)
    assert estado is not None and estado["ultima_chave_c13"] == k_c13_2


def test_executar_ciclo_goes19_abi_sem_pontos_e_erro_auxiliar_reportado():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    srv.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([]))
    with srv:
        res_vazio = asyncio.run(
            executar_ciclo_goes19_abi(
                ConfiguracaoColetaAbi(
                    cliente_r2=r2,
                    url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
                    url_goes19_s3=srv.url_base,
                    agora=datetime(2026, 12, 29, 3, 38, tzinfo=UTC),
                )
            )
        )
    assert res_vazio["status"] == "sem_pontos"

    # Período noturno (03:38 UTC) pula DSRF automaticamente e captura erro 500 em ACHAF
    srv2 = ServidorHttpFake()
    srv2.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([("p1", "P", "BH", "MG", -19.92, -43.93)]))
    k0 = "ABI-L2-CMIPF/2026/363/03/OR_ABI-L2-CMIPF-M6C13_G19_s20263630310211_e20263630319531_c20263630319591.nc"
    for h in (1, 2):
        srv2.registrar(f"/?list-type=2&prefix=ABI-L2-CMIPF/2026/363/{h:02d}/&max-keys=1000", gerar_xml_list_keys_s3([]), "application/xml")
        srv2.registrar(f"/?list-type=2&prefix=ABI-L2-ACHAF/2026/363/{h:02d}/&max-keys=1000", gerar_xml_list_keys_s3([]), "application/xml")
    srv2.registrar("/?list-type=2&prefix=ABI-L2-CMIPF/2026/363/03/&max-keys=1000", gerar_xml_list_keys_s3([k0]), "application/xml")
    srv2.programar_falhas("/?list-type=2&prefix=ABI-L2-ACHAF/2026/363/03/&max-keys=1000", [500, 500, 500, 500, 500])
    srv2.registrar(f"/{k0}", _gerar_netcdf_abi_real("CMI", -19.92, -43.93, 275.0, 280.0))

    with srv2:
        res_err = asyncio.run(
            executar_ciclo_goes19_abi(
                ConfiguracaoColetaAbi(
                    cliente_r2=ClienteR2Fake(),
                    url_indice_picos=f"{srv2.url_base}/v4/indice.binarypb",
                    url_goes19_s3=srv2.url_base,
                    atraso_retry_s=0.01,
                    agora=datetime(2026, 12, 29, 3, 38, tzinfo=UTC),
                )
            )
        )
    assert res_err["status"] == "ok"
    assert len(res_err["erros"]) == 1  # type: ignore[arg-type]
