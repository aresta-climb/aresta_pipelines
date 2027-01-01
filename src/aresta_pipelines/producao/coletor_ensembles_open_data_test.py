# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais dos coletores diretos de ensembles Open Data (AWS e GCS)."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_grib2_inpe_merge_bytes,
    gerar_netcdf_mogreps_bytes,
)
from aresta_pipelines.producao.coletor_ensembles_open_data import (
    FONTES_ENSEMBLES_OPEN_DATA,
    coalescer_faixas_bytes,
    coletar_aigefs_open_data,
    coletar_ecmwf_cape_open_data,
    coletar_ecmwf_ifs_ens_12z_open_data,
    coletar_fonte_ensemble_open_data,
    coletar_gefs_cape_open_data,
    coletar_ukmo_mogreps_open_data,
    gerar_ciclos_candidatos_utc,
    parsear_idx_noaa,
)
from aresta_pipelines.producao.pontos_producao import PontoProducao


def _montar_grib2_e_idx_noaa(
    mensagens: list[tuple[str, np.ndarray]],
    lat_ini: float = -23.0,
    lon_ini_360: float = 315.0,
    passo: float = 0.5,
) -> tuple[bytes, bytes]:
    """Concatena mensagens GRIB2 reais e gera o arquivo `.idx` correspondente."""
    buf = bytearray()
    linhas_idx: list[str] = []
    for num, (desc, arr) in enumerate(mensagens, start=1):
        offset = len(buf)
        msg = gerar_grib2_inpe_merge_bytes(arr, lat_ini=lat_ini, lon_ini_360=lon_ini_360, passo=passo)
        buf.extend(msg)
        linhas_idx.append(f"{num}:{offset}:d=2026122900:{desc}:ENS=+0")
    return bytes(buf), ("\n".join(linhas_idx) + "\n").encode("utf-8")


def test_utilitarios_de_indice_e_ciclos_open_data():
    assert FONTES_ENSEMBLES_OPEN_DATA == (
        "ncep_aigefs025",
        "ncep_gefs025_cape",
        "ecmwf_ifs025_ensemble_cape",
        "ecmwf_ifs025_ensemble_12z",
        "ukmo_global_ensemble_20km",
    )
    agora = datetime(2026, 12, 29, 14, 30, tzinfo=UTC)
    ciclos = gerar_ciclos_candidatos_utc(agora, horas_janela=18)
    assert [c.strftime("%Y%m%d%H") for c in ciclos] == [
        "2026122912",
        "2026122906",
        "2026122900",
        "2026122818",
    ]

    idx_txt = "1:0:d=2026122900:UGRD:10 m above ground:6 hour fcst:ENS=+0\n2:100:d=2026122900:VGRD:10 m above ground:6 hour fcst:ENS=+0\n3:250:d=2026122900:APCP:surface:0-6 hour acc fcst:ENS=+0\n"
    regs = parsear_idx_noaa(idx_txt)
    assert [(r[1], r[2]) for r in regs] == [(0, 99), (100, 249), (250, None)]

    assert coalescer_faixas_bytes([]) == []
    assert coalescer_faixas_bytes([(0, 99), (100, 249), (500, None)]) == [(0, 249), (500, None)]
    assert coalescer_faixas_bytes([(0, 99), (120, None), (200, 250)]) == [(0, 99), (120, None)]


def test_coletar_aigefs_open_data_extrai_range_grib2_converte_unidades_e_respeita_ponteiro():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    agora = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
    init_dt = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)
    init_ts = int(init_dt.timestamp())

    # Grade 9x9 cobrindo lat -23..-19 (passo 0.5) e lon 315..319 (= -45..-41)
    # Ponto público: -19.5, -43.5 (iy=7, ix=3); Calibração: -22.5, -43.0 (iy=1, ix=4)
    for m_idx, mem in enumerate(("mem000", "mem001")):
        for passo in (6, 12):
            u = np.full((9, 9), 3.0 + m_idx, dtype=np.float64)
            v = np.full((9, 9), 4.0 + m_idx, dtype=np.float64)
            tmp_k = np.full((9, 9), 293.15 + m_idx * 2.0, dtype=np.float64)  # 20C e 22C
            prmsl = np.full((9, 9), 101325.0, dtype=np.float64)
            apcp = np.full((9, 9), 1.0 + m_idx * 9.0, dtype=np.float64)  # 1 mm e 10 mm
            msgs = [
                ("UGRD:10 m above ground:6 hour fcst", u),
                ("VGRD:10 m above ground:6 hour fcst", v),
                ("TMP:2 m above ground:6 hour fcst", tmp_k),
                ("PRMSL:mean sea level:6 hour fcst", prmsl),
            ]
            # No passo 12 do mem001 omite APCP para exercitar variável opcional ausente no .idx
            if not (passo == 12 and m_idx == 1):
                msgs.append(("APCP:surface:0-6 hour acc fcst", apcp))
            grib_bytes, idx_bytes = _montar_grib2_e_idx_noaa(msgs)
            base_k = f"/EAGLE_ensemble/aigefs.20261229/00/{mem}/model/atmos/grib2/aigefs.t00z.sfc.f{passo:03d}.grib2"
            srv.registrar(base_k, grib_bytes)
            srv.registrar(f"{base_k}.idx", idx_bytes, "text/plain")

    pub = [PontoProducao("publico", -19.5, -43.5)]
    cal = [PontoProducao("calibracao", -22.5, -43.0)]

    with srv:
        # Sem rodada disponível quando janela não encontra sentinela
        r_indisp = asyncio.run(
            coletar_aigefs_open_data(
                0,
                pub,
                cal,
                r2,
                url_base=srv.url_base,
                membros=("mem000", "mem001"),
                passos_horas=(6, 12),
                passo_sentinela=12,
                agora=datetime(2026, 12, 27, 0, 0, tzinfo=UTC),
                atraso_retry_s=0.01,
            )
        )
        assert r_indisp["status"] == "rodada_indisponivel"

        # Sem pontos
        r_sem_pts = asyncio.run(
            coletar_aigefs_open_data(
                0, [], [], r2, url_base=srv.url_base, membros=("mem000", "mem001"), passos_horas=(6, 12), passo_sentinela=12, agora=agora, atraso_retry_s=0.01
            )
        )
        assert r_sem_pts["status"] == "sem_pontos"

        # Já coletado -> idempotente
        r_igual = asyncio.run(
            coletar_aigefs_open_data(
                init_ts,
                pub,
                cal,
                r2,
                url_base=srv.url_base,
                membros=("mem000", "mem001"),
                passos_horas=(6, 12),
                passo_sentinela=12,
                agora=agora,
                atraso_retry_s=0.01,
            )
        )
        assert r_igual["status"] == "sem_rodada_nova"

        # Coleta real via HTTP Range (passo 18 retorna 404 -> tolerado)
        r_ok = asyncio.run(
            coletar_aigefs_open_data(
                0,
                pub,
                cal,
                r2,
                url_base=srv.url_base,
                membros=("mem000", "mem001"),
                passos_horas=(6, 12, 18),
                passo_sentinela=12,
                agora=agora,
                atraso_retry_s=0.01,
            )
        )

    assert r_ok["status"] == "ok"
    assert r_ok["init_ts"] == init_ts
    assert len(r_ok["chaves"]) == 2
    # Deve ter usado HTTP Range (pula PRMSL!)
    assert any(rng is not None for _, _, rng in srv.requisicoes)

    df_pub = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_ok["chaves"][0])))
    assert df_pub.height == 2
    assert abs(float(df_pub["chuva_mm"][0]) - 5.5) < 0.05
    assert abs(float(df_pub["temp_c"][0]) - 21.0) < 0.05
    # Vento: hypot(3,4)*3.6 = 18.0 km/h e hypot(4,5)*3.6 = 23.05 km/h -> média ~20.52
    assert abs(float(df_pub["vento_kmh"][0]) - ((5.0 + float(np.hypot(4.0, 5.0))) * 3.6 / 2.0)) < 0.1
    assert df_pub["chuva_membros_mm"][0].to_list() == [1.0, 10.0]


def test_coletar_gefs_cape_open_data_extrai_cape_surface_via_range_e_trata_404_parcial():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    agora = datetime(2026, 12, 29, 15, 0, tzinfo=UTC)
    init_ts = int(datetime(2026, 12, 29, 12, 0, tzinfo=UTC).timestamp())

    for m_idx, mem in enumerate(("gec00", "gep01")):
        for passo in (0, 3):
            cape_arr = np.full((9, 9), 400.0 + m_idx * 800.0 + passo * 10.0, dtype=np.float64)
            outro = np.full((9, 9), 10.0, dtype=np.float64)
            msgs = [("TMP:2 m above ground:3 hour fcst", outro)]
            # No passo 0 de gep01 omite CAPE:surface para testar índice sem a variável
            if not (passo == 0 and m_idx == 1):
                msgs.append(("CAPE:surface:3 hour fcst", cape_arr))
            msgs.append(("CAPE:180-0 mb above ground:3 hour fcst", outro))
            grib_b, idx_b = _montar_grib2_e_idx_noaa(msgs)
            base_k = f"/gefs.20261229/12/atmos/pgrb2sp25/{mem}.t12z.pgrb2s.0p25.f{passo:03d}"
            srv.registrar(base_k, grib_b)
            srv.registrar(f"{base_k}.idx", idx_b, "text/plain")

    pub = [PontoProducao("publico", -19.5, -43.5)]
    with srv:
        assert asyncio.run(
            coletar_gefs_cape_open_data(
                0, pub, [], r2, url_base=srv.url_base, membros=("gec00", "gep01"), passos_horas=(0, 3), passo_sentinela=3, agora=datetime(2026, 12, 27, 0, 0, tzinfo=UTC), atraso_retry_s=0.01
            )
        )["status"] == "rodada_indisponivel"
        assert asyncio.run(
            coletar_gefs_cape_open_data(
                init_ts, pub, [], r2, url_base=srv.url_base, membros=("gec00", "gep01"), passos_horas=(0, 3), passo_sentinela=3, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_rodada_nova"
        assert asyncio.run(
            coletar_gefs_cape_open_data(
                0, [], [], r2, url_base=srv.url_base, membros=("gec00", "gep01"), passos_horas=(0, 3), passo_sentinela=3, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_pontos"

        # Passo 6 retorna 404 -> tolerado mantendo passos 0 e 3
        r_ok = asyncio.run(
            coletar_gefs_cape_open_data(
                0,
                pub,
                [],
                r2,
                url_base=srv.url_base,
                membros=("gec00", "gep01"),
                passos_horas=(0, 3, 6),
                passo_sentinela=3,
                agora=agora,
                atraso_retry_s=0.01,
            )
        )

    assert r_ok["status"] == "ok"
    df = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_ok["chaves"][0])))
    assert df.height == 2
    r3 = df.filter(pl.col("lead_hours") == 3)
    # gec00 = 430, gep01 = 1230 -> média 830, max 1230, prob_500 = 0.5, prob_1000 = 0.5
    assert abs(float(r3["cape_media"][0]) - 830.0) < 0.2
    assert abs(float(r3["cape_max"][0]) - 1230.0) < 0.2
    assert abs(float(r3["prob_cape_500"][0]) - 0.5) < 1e-4
    assert abs(float(r3["prob_cape_1000"][0]) - 0.5) < 1e-4


def test_coletar_ecmwf_cape_open_data_combina_oper_e_enfo_e_tolera_horizonte_curto():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    agora = datetime(2026, 12, 29, 9, 0, tzinfo=UTC)
    init_ts = int(datetime(2026, 12, 29, 6, 0, tzinfo=UTC).timestamp())

    # Registra passo 0 e passo 6 (passo 150 fica 404 para simular ciclo curto 06Z!)
    for passo in (0, 6):
        # enfo: 2 membros pf (1 e 2) + 1 mensagem irrelevante ("2t")
        m_other = gerar_grib2_inpe_merge_bytes(np.full((9, 9), 295.0), lat_ini=-23.0, lon_ini_360=-45.0, passo=0.5)
        m_pf1 = gerar_grib2_inpe_merge_bytes(np.full((9, 9), 600.0 + passo * 10.0), lat_ini=-23.0, lon_ini_360=-45.0, passo=0.5)
        m_pf2 = gerar_grib2_inpe_merge_bytes(np.full((9, 9), 1200.0 + passo * 10.0), lat_ini=-23.0, lon_ini_360=-45.0, passo=0.5)
        grib_enfo = m_other + m_pf1 + m_pf2
        idx_enfo = "\n".join(
            [
                json.dumps({"param": "2t", "type": "pf", "number": "1", "_offset": 0, "_length": len(m_other)}),
                json.dumps({"param": "mucape", "type": "pf", "number": "1", "_offset": len(m_other), "_length": len(m_pf1)}),
                json.dumps({"param": "mucape", "type": "pf", "number": "2", "_offset": len(m_other) + len(m_pf1), "_length": len(m_pf2)}),
            ]
        ).encode("utf-8")
        srv.registrar(f"/20261229/06z/ifs/0p25/enfo/20261229060000-{passo}h-enfo-ef.grib2", grib_enfo)
        srv.registrar(f"/20261229/06z/ifs/0p25/enfo/20261229060000-{passo}h-enfo-ef.index", idx_enfo, "text/plain")

        # oper: controle apenas no passo 6 (no passo 0 testa ausência opcional de oper)
        if passo == 6:
            m_cf = gerar_grib2_inpe_merge_bytes(np.full((9, 9), 300.0), lat_ini=-23.0, lon_ini_360=-45.0, passo=0.5)
            idx_cf = json.dumps({"param": "mucape", "type": "fc", "_offset": 0, "_length": len(m_cf)}).encode("utf-8")
            srv.registrar(f"/20261229/06z/ifs/0p25/oper/20261229060000-{passo}h-oper-fc.grib2", m_cf)
            srv.registrar(f"/20261229/06z/ifs/0p25/oper/20261229060000-{passo}h-oper-fc.index", idx_cf, "text/plain")

    pub = [PontoProducao("publico", -19.5, -43.5)]
    with srv:
        assert asyncio.run(
            coletar_ecmwf_cape_open_data(
                0, pub, [], r2, url_base=srv.url_base, passos_horas=(0, 6), passo_sentinela=6, agora=datetime(2026, 12, 27, 0, 0, tzinfo=UTC), atraso_retry_s=0.01
            )
        )["status"] == "rodada_indisponivel"
        assert asyncio.run(
            coletar_ecmwf_cape_open_data(
                init_ts, pub, [], r2, url_base=srv.url_base, passos_horas=(0, 6), passo_sentinela=6, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_rodada_nova"
        assert asyncio.run(
            coletar_ecmwf_cape_open_data(
                0, [], [], r2, url_base=srv.url_base, passos_horas=(0, 6), passo_sentinela=6, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_pontos"

        r_ok = asyncio.run(
            coletar_ecmwf_cape_open_data(
                0,
                pub,
                [],
                r2,
                url_base=srv.url_base,
                passos_horas=(0, 6, 150),
                passo_sentinela=6,
                agora=agora,
                atraso_retry_s=0.01,
            )
        )

    assert r_ok["status"] == "ok"
    df = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_ok["chaves"][0])))
    assert df.height == 2
    r6 = df.filter(pl.col("lead_hours") == 6)
    # No passo 6: oper=300, pf1=660, pf2=1260 -> média = 740, max = 1260, prob_500 = 2/3, prob_1000 = 1/3
    assert abs(float(r6["cape_media"][0]) - 740.0) < 0.2
    assert abs(float(r6["cape_max"][0]) - 1260.0) < 0.2
    assert abs(float(r6["prob_cape_500"][0]) - (2.0 / 3.0)) < 1e-3
    assert abs(float(r6["prob_cape_1000"][0]) - (1.0 / 3.0)) < 1e-3


def test_coletar_ukmo_mogreps_open_data_converte_unidades_e_unifica_cadencia_1h_e_3h():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    agora = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
    init_dt = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)
    init_ts = int(init_dt.timestamp())

    lats = np.array([-23.0, -22.5, -19.5], dtype=np.float32)
    lons = np.array([-44.0, -43.5, -43.0], dtype=np.float32)

    def _reg_ukmo(passo_h: int, sufixo: str, nome_ds: str, vals_m: list[float]) -> None:
        val_dt = init_dt + timedelta(hours=passo_h)
        arr = np.stack([np.full((3, 3), v, dtype=np.float32) for v in vals_m], axis=0)
        nc = gerar_netcdf_mogreps_bytes(nome_ds, arr, lats, lons)
        chave = (
            f"/global-ensemble/2026/12/29/T0000Z/"
            f"{val_dt.strftime('%Y%m%dT%H%MZ')}-PT{passo_h:04d}H00M-{sufixo}"
        )
        srv.registrar(chave, nc)

    # Passo 1h (só precipitação PT01H: 0.002 m = 2.0 mm e 0.012 m = 12.0 mm)
    _reg_ukmo(1, "precipitation_accumulation-PT01H.nc", "lwe_thickness_of_precipitation_amount", [0.002, 0.012])
    # Passo 3h (precipitação PT01H + todos os 4 campos de estado)
    _reg_ukmo(3, "precipitation_accumulation-PT01H.nc", "lwe_thickness_of_precipitation_amount", [0.0, 0.004])
    _reg_ukmo(3, "temperature_at_screen_level.nc", "air_temperature", [293.15, 297.15])  # 20C e 24C
    _reg_ukmo(3, "relative_humidity_at_screen_level.nc", "relative_humidity", [0.60, 0.80])  # 60% e 80%
    _reg_ukmo(3, "wind_speed_at_10m.nc", "wind_speed", [5.0, 10.0])  # 18 km/h e 36 km/h
    _reg_ukmo(3, "CAPE_surface.nc", "atmosphere_convective_available_potential_energy_wrt_surface", [600.0, 1400.0])
    # Passo 135h (precipitação PT03H: 0.005 m = 5.0 mm)
    _reg_ukmo(135, "precipitation_accumulation-PT03H.nc", "lwe_thickness_of_precipitation_amount", [0.005, 0.005])

    pub = [PontoProducao("publico", -19.5, -43.5)]
    cal = [PontoProducao("calibracao", -22.5, -43.0)]

    with srv:
        assert asyncio.run(
            coletar_ukmo_mogreps_open_data(
                0, pub, cal, r2, url_base=srv.url_base, passos_precip_1h=(1, 3), passos_precip_3h=(135,), passos_estado=(3,), passo_sentinela=3, agora=datetime(2026, 12, 27, 0, 0, tzinfo=UTC), atraso_retry_s=0.01
            )
        )["status"] == "rodada_indisponivel"
        assert asyncio.run(
            coletar_ukmo_mogreps_open_data(
                init_ts, pub, cal, r2, url_base=srv.url_base, passos_precip_1h=(1, 3), passos_precip_3h=(135,), passos_estado=(3,), passo_sentinela=3, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_rodada_nova"
        assert asyncio.run(
            coletar_ukmo_mogreps_open_data(
                0, [], [], r2, url_base=srv.url_base, passos_precip_1h=(1, 3), passos_precip_3h=(135,), passos_estado=(3,), passo_sentinela=3, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_pontos"

        r_ok = asyncio.run(
            coletar_ukmo_mogreps_open_data(
                0,
                pub,
                cal,
                r2,
                url_base=srv.url_base,
                passos_precip_1h=(1, 3),
                passos_precip_3h=(135,),
                passos_estado=(0, 3),  # passo 0 retorna 404 -> tolerado
                passo_sentinela=3,
                agora=agora,
                atraso_retry_s=0.01,
            )
        )

    assert r_ok["status"] == "ok"
    assert len(r_ok["chaves"]) == 2
    df = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_ok["chaves"][0])))
    assert df["lead_hours"].to_list() == [1, 3, 135]

    r1 = df.filter(pl.col("lead_hours") == 1)
    assert abs(float(r1["chuva_mm"][0]) - 7.0) < 0.05
    assert r1["chuva_membros_mm"][0].to_list() == [2.0, 12.0]
    assert np.isnan(float(r1["temp_c"][0]))

    r3 = df.filter(pl.col("lead_hours") == 3)
    assert abs(float(r3["temp_c"][0]) - 22.0) < 0.05
    assert abs(float(r3["umidade_relativa_pct"][0]) - 70.0) < 0.05
    assert abs(float(r3["vento_kmh"][0]) - 27.0) < 0.05
    assert abs(float(r3["cape_media"][0]) - 1000.0) < 0.1
    assert abs(float(r3["prob_cape_500"][0]) - 1.0) < 1e-4
    assert abs(float(r3["prob_cape_1000"][0]) - 0.5) < 1e-4

    r135 = df.filter(pl.col("lead_hours") == 135)
    assert abs(float(r135["chuva_mm"][0]) - 5.0) < 0.05


def test_despachante_coletar_fonte_ensemble_open_data_roteia_fontes_e_rejeita_desconhecida():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    pub = [PontoProducao("publico", -19.5, -43.5)]
    agora = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
    with srv:
        for fid in FONTES_ENSEMBLES_OPEN_DATA:
            res = asyncio.run(
                coletar_fonte_ensemble_open_data(
                    fid,
                    0,
                    pub,
                    [],
                    r2,
                    url_aigefs_s3=srv.url_base,
                    url_gefs_s3=srv.url_base,
                    url_ecmwf_gcs=srv.url_base,
                    url_ukmo_mogreps_s3=srv.url_base,
                    agora=agora,
                    atraso_retry_s=0.01,
                )
            )
            assert res == {"fonte_id": fid, "status": "rodada_indisponivel"}

    with pytest.raises(ValueError, match="Fonte ensemble Open Data desconhecida"):
        asyncio.run(coletar_fonte_ensemble_open_data("modelo_inexistente", 0, [], [], r2))


def test_coletar_ecmwf_ifs_ens_12z_open_data_diferencia_acumulados_e_filtra_apenas_12z():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    # Mesmo às 21:00 UTC (ciclo 18Z já passou), deve selecionar exclusivamente o ciclo 12Z!
    agora = datetime(2026, 12, 29, 21, 0, tzinfo=UTC)
    init_dt = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    init_ts = int(init_dt.timestamp())

    def _montar_arquivo_ecmwf(msgs: list[tuple[dict[str, str], np.ndarray]]) -> tuple[bytes, bytes]:
        buf = bytearray()
        linhas = []
        for meta_m, arr in msgs:
            off = len(buf)
            b = gerar_grib2_inpe_merge_bytes(arr, lat_ini=-23.0, lon_ini_360=-45.0, passo=0.5)
            buf.extend(b)
            linhas.append(json.dumps({**meta_m, "_offset": off, "_length": len(b)}))
        return bytes(buf), ("\n".join(linhas) + "\n").encode("utf-8")

    # Registra ciclo 18Z também para provar que NÃO é escolhido (apenas 12Z!)
    g18, i18 = _montar_arquivo_ecmwf([({"param": "2t", "type": "pf", "number": "1"}, np.full((9, 9), 300.0))])
    srv.registrar("/20261229/18z/ifs/0p25/enfo/20261229180000-6h-enfo-ef.grib2", g18)
    srv.registrar("/20261229/18z/ifs/0p25/enfo/20261229180000-6h-enfo-ef.index", i18, "text/plain")

    # Passos 0h, 3h, 6h do ciclo 12Z com membros pf fora de ordem (2 antes de 1!) + controle oper-fc
    # tp acumulado em metros (0 -> 0.002 -> 0.005 para pf1 => incrementos 0, 2 mm, 3 mm; 0 -> 0.004 -> 0.014 para pf2 => 0, 4 mm, 10 mm)
    # ssrd acumulado em J/m² (passo 3h = 10800 s -> 3.24e6 J/m² = 300 W/m²; passo 6h com spike > 1400 W/m² no pf2 -> NaN!)
    dados_pf = {
        0: {
            "2": {"tp": 0.0, "2t": 295.15, "2d": 290.15, "10u": 3.0, "10v": 4.0, "ssrd": 0.0},
            "1": {"tp": 0.0, "2t": 293.15, "2d": 288.15, "10u": 0.0, "10v": 0.0, "ssrd": 0.0},
        },
        3: {
            "2": {"tp": 0.004, "2t": 297.15, "2d": 291.15, "10u": 3.0, "10v": 4.0, "ssrd": 3_240_000.0},
            "1": {"tp": 0.002, "2t": 295.15, "2d": 289.15, "10u": 0.0, "10v": 0.0, "ssrd": 5_400_000.0},
        },
        6: {
            "2": {"tp": 0.014, "2t": 299.15, "2d": 292.15, "10u": 3.0, "10v": 4.0, "ssrd": 25_000_000.0},
            "1": {"tp": 0.005, "2t": 297.15, "2d": 290.15, "10u": 0.0, "10v": 0.0, "ssrd": 10_800_000.0},
        },
    }
    for passo, mems in dados_pf.items():
        msgs_ef: list[tuple[dict[str, str], np.ndarray]] = [
            ({"param": "msl", "type": "pf", "number": "1"}, np.full((9, 9), 101325.0))
        ]
        for num, vals in mems.items():
            for param, val in vals.items():
                msgs_ef.append(({"param": param, "type": "pf", "number": num}, np.full((9, 9), val)))
        g_ef, i_ef = _montar_arquivo_ecmwf(msgs_ef)
        srv.registrar(f"/20261229/12z/ifs/0p25/enfo/20261229120000-{passo}h-enfo-ef.grib2", g_ef)
        srv.registrar(f"/20261229/12z/ifs/0p25/enfo/20261229120000-{passo}h-enfo-ef.index", i_ef, "text/plain")

        # Controle oper-fc presente nos passos 3 e 6 (ausente no passo 0 para testar ausência parcial)
        if passo in (3, 6):
            tp_c = 0.001 if passo == 3 else 0.002
            ssrd_c = 4_320_000.0 if passo == 3 else 8_640_000.0
            msgs_op = [
                ({"param": "tp", "type": "fc"}, np.full((9, 9), tp_c)),
                ({"param": "2t", "type": "fc"}, np.full((9, 9), 294.15)),
                ({"param": "2d", "type": "fc"}, np.full((9, 9), 289.15)),
                ({"param": "10u", "type": "fc"}, np.full((9, 9), 0.0)),
                ({"param": "10v", "type": "fc"}, np.full((9, 9), 5.0)),
                ({"param": "ssrd", "type": "fc"}, np.full((9, 9), ssrd_c)),
            ]
            g_op, i_op = _montar_arquivo_ecmwf(msgs_op)
            srv.registrar(f"/20261229/12z/ifs/0p25/oper/20261229120000-{passo}h-oper-fc.grib2", g_op)
            srv.registrar(f"/20261229/12z/ifs/0p25/oper/20261229120000-{passo}h-oper-fc.index", i_op, "text/plain")

    pub = [PontoProducao("publico", -19.5, -43.5)]
    cal = [PontoProducao("calibracao", -22.5, -43.0)]
    with srv:
        assert asyncio.run(
            coletar_ecmwf_ifs_ens_12z_open_data(
                0, pub, cal, r2, url_base=srv.url_base, passos_horas=(0, 3, 6), passo_sentinela=6, agora=datetime(2026, 12, 27, 0, 0, tzinfo=UTC), atraso_retry_s=0.01
            )
        )["status"] == "rodada_indisponivel"
        assert asyncio.run(
            coletar_ecmwf_ifs_ens_12z_open_data(
                init_ts, pub, cal, r2, url_base=srv.url_base, passos_horas=(0, 3, 6), passo_sentinela=6, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_rodada_nova"
        assert asyncio.run(
            coletar_ecmwf_ifs_ens_12z_open_data(
                0, [], [], r2, url_base=srv.url_base, passos_horas=(0, 3, 6), passo_sentinela=6, agora=agora, atraso_retry_s=0.01
            )
        )["status"] == "sem_pontos"

        # Passo 9 retorna 404 -> tolerado
        r_ok = asyncio.run(
            coletar_ecmwf_ifs_ens_12z_open_data(
                0,
                pub,
                cal,
                r2,
                url_base=srv.url_base,
                passos_horas=(0, 3, 6, 9),
                passo_sentinela=6,
                agora=agora,
                atraso_retry_s=0.01,
            )
        )

    assert r_ok["status"] == "ok"
    assert r_ok["init_ts"] == init_ts
    assert len(r_ok["chaves"]) == 2
    df = pl.read_parquet(io.BytesIO(r2.baixar_objeto(r_ok["chaves"][0])))
    assert df["lead_hours"].to_list() == [0, 3, 6]

    # Passo 6h: incrementos de chuva são cf=1.0 mm, pf1=3.0 mm, pf2=10.0 mm -> média = 4.667 mm
    r6 = df.filter(pl.col("lead_hours") == 6)
    assert abs(float(r6["chuva_mm"][0]) - (14.0 / 3.0)) < 0.1
    assert r6["chuva_membros_mm"][0].to_list() == [1.0, 3.0, 10.0]
    # Radiação no passo 6h: cf=400 W/m², pf1=500 W/m², pf2=(25e6-3.24e6)/10800=2014 W/m² (>1400 -> NaN!) => média = 450 W/m²
    assert abs(float(r6["radiacao_solar_wm2"][0]) - 450.0) < 2.0
    # Temp passo 6h: cf=21°C, pf1=24°C, pf2=26°C -> média = 23.67°C; Td: cf=16°C, pf1=17°C, pf2=19°C -> 52/3
    assert abs(float(r6["temp_c"][0]) - (71.0 / 3.0)) < 0.1
    assert abs(float(r6["ponto_orvalho_c"][0]) - (52.0 / 3.0)) < 0.1
    # Vento passo 6h: cf=18 km/h, pf1=0 km/h, pf2=18 km/h -> média = 12 km/h
    assert abs(float(r6["vento_kmh"][0]) - 12.0) < 0.1


def test_ecmwf_e_ukmo_exigem_sentinela_168h_e_tratam_corrida_404_grib2_como_rodada_indisponivel():
    import inspect

    from aresta_pipelines.configuracao import HORIZONTE_ANALISE_HORAS

    assert inspect.signature(coletar_ecmwf_cape_open_data).parameters["passo_sentinela"].default == HORIZONTE_ANALISE_HORAS
    assert inspect.signature(coletar_ukmo_mogreps_open_data).parameters["passo_sentinela"].default == HORIZONTE_ANALISE_HORAS

    pub = [PontoProducao("publico", -19.5, -43.5)]
    m_cape = gerar_grib2_inpe_merge_bytes(np.full((9, 9), 500.0), lat_ini=-23.0, lon_ini_360=-45.0, passo=0.5)
    idx_cape = json.dumps({"param": "mucape", "type": "pf", "number": "1", "_offset": 0, "_length": len(m_cape)}).encode("utf-8")

    # 1. Ciclo longo 00Z: apenas 144h publicado (168h ausente) -> rodada_indisponivel
    srv_00z = ServidorHttpFake()
    r2_00z = ClienteR2Fake()
    srv_00z.registrar("/20261229/00z/ifs/0p25/enfo/20261229000000-144h-enfo-ef.index", idx_cape, "text/plain")
    srv_00z.registrar("/20261229/00z/ifs/0p25/enfo/20261229000000-144h-enfo-ef.grib2", m_cape)
    # 168h tem apenas .index sem .grib2 -> também deve permanecer indisponível
    srv_00z.registrar("/20261229/00z/ifs/0p25/enfo/20261229000000-168h-enfo-ef.index", idx_cape, "text/plain")
    with srv_00z:
        r_parcial = asyncio.run(
            coletar_ecmwf_cape_open_data(
                0,
                pub,
                [],
                r2_00z,
                url_base=srv_00z.url_base,
                passos_horas=(144, 168),
                agora=datetime(2026, 12, 29, 8, 8, tzinfo=UTC),
                atraso_retry_s=0.01,
            )
        )
    assert r_parcial == {"fonte_id": "ecmwf_ifs025_ensemble_cape", "status": "rodada_indisponivel"}

    # 2. Ciclo curto 06Z (ECMWF limita 06Z/18Z a 144h): sentinela adapta para 144h e coleta com sucesso
    srv_06z = ServidorHttpFake()
    r2_06z = ClienteR2Fake()
    srv_06z.registrar("/20261229/06z/ifs/0p25/enfo/20261229060000-144h-enfo-ef.index", idx_cape, "text/plain")
    srv_06z.registrar("/20261229/06z/ifs/0p25/enfo/20261229060000-144h-enfo-ef.grib2", m_cape)
    with srv_06z:
        r_06z = asyncio.run(
            coletar_ecmwf_cape_open_data(
                0,
                pub,
                [],
                r2_06z,
                url_base=srv_06z.url_base,
                passos_horas=(144, 168),
                agora=datetime(2026, 12, 29, 14, 10, tzinfo=UTC),
                atraso_retry_s=0.01,
            )
        )
    assert r_06z["status"] == "ok"

    # 3. Corrida GCS: sentinela 168h pronto (.index + .grib2), mas passo intermediário 162h tem .index sem .grib2 -> rodada_indisponivel sem erro
    srv_race = ServidorHttpFake()
    r2_race = ClienteR2Fake()
    srv_race.registrar("/20261229/00z/ifs/0p25/enfo/20261229000000-168h-enfo-ef.index", idx_cape, "text/plain")
    srv_race.registrar("/20261229/00z/ifs/0p25/enfo/20261229000000-168h-enfo-ef.grib2", m_cape)
    srv_race.registrar("/20261229/00z/ifs/0p25/enfo/20261229000000-162h-enfo-ef.index", idx_cape, "text/plain")
    with srv_race:
        r_race = asyncio.run(
            coletar_ecmwf_cape_open_data(
                0,
                pub,
                [],
                r2_race,
                url_base=srv_race.url_base,
                passos_horas=(162, 168),
                agora=datetime(2026, 12, 29, 8, 8, tzinfo=UTC),
                atraso_retry_s=0.01,
            )
        )
    assert r_race == {"fonte_id": "ecmwf_ifs025_ensemble_cape", "status": "rodada_indisponivel"}
    assert r2_race.objetos == {}

    # 4. Mesma proteção no coletor 12Z completo: .index existe em 162h sem .grib2 -> rodada_indisponivel
    idx_12z = json.dumps({"param": "2t", "type": "pf", "number": "1", "_offset": 0, "_length": len(m_cape)}).encode("utf-8")
    srv_12z = ServidorHttpFake()
    r2_12z = ClienteR2Fake()
    srv_12z.registrar("/20261229/12z/ifs/0p25/enfo/20261229120000-168h-enfo-ef.index", idx_12z, "text/plain")
    srv_12z.registrar("/20261229/12z/ifs/0p25/enfo/20261229120000-168h-enfo-ef.grib2", m_cape)
    srv_12z.registrar("/20261229/12z/ifs/0p25/enfo/20261229120000-162h-enfo-ef.index", idx_12z, "text/plain")
    with srv_12z:
        r_12z_race = asyncio.run(
            coletar_ecmwf_ifs_ens_12z_open_data(
                0,
                pub,
                [],
                r2_12z,
                url_base=srv_12z.url_base,
                passos_horas=(162, 168),
                agora=datetime(2026, 12, 29, 20, 8, tzinfo=UTC),
                atraso_retry_s=0.01,
            )
        )
    assert r_12z_race == {"fonte_id": "ecmwf_ifs025_ensemble_12z", "status": "rodada_indisponivel"}
    assert r2_12z.objetos == {}
