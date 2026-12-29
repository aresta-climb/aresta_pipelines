# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais (TDD, zero mocks) dos coletores CPTEC/INPE WRF 7 km e MONAN 10 km."""

from __future__ import annotations

import asyncio
import io
import json
import struct
from datetime import UTC, date, datetime

import h5py
import numpy as np
import polars as pl
import pytest

from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_indice_binarypb_bytes,
)
from aresta_pipelines.producao.coletor_cptec_modelos import (
    VARIAVEIS_MONAN_ALVO,
    ConfiguracaoColetaCptec,
    LeitorHttpRangePaginado,
    coletar_rodada_cptec_monan_10km,
    coletar_rodada_cptec_wrf_7km,
    deduplicar_celulas_grade_eixos,
    executar_ciclo_cptec_modelos,
    mapear_chunks_hdf5_monan_http,
    parsear_ctl_wrf,
    parsear_idx_wrf,
    planejar_ranges_wrf_passo,
)
from aresta_pipelines.producao.pontos_producao import PontoProducao
from aresta_pipelines.producao.r2_sigv4 import CHAVE_ESTADO_COLETA_CPTEC, ler_json_r2


def _gerar_grib2_campo(
    valor: float,
    *,
    param_cat: int,
    param_num: int,
    lat_ini: float = -20.0,
    lon_ini_360: float = 316.0,
    passo: float = 0.07,
) -> bytes:
    """Gera mensagem GRIB2 WMO (Template 3.0 + 4.0 + 5.0) com escala decimal correta (`Y=(R+X)/10^D`)."""
    ny, nx = 2, 2
    npts = ny * nx
    lat_fim = lat_ini + (ny - 1) * passo
    lon_fim = lon_ini_360 + (nx - 1) * passo

    def _s32(v: int) -> bytes:
        return struct.pack(">I", (1 << 31) | abs(v)) if v < 0 else struct.pack(">I", v)

    sec1_b = struct.pack(">HHBBBHBBBBBBB", 46, 0, 2, 0, 1, 2026, 12, 29, 0, 0, 0, 0, 0)
    sec1 = struct.pack(">IB", 5 + len(sec1_b), 1) + sec1_b
    sec3_b = (
        struct.pack(">BIBBH", 0, npts, 0, 0, 0)
        + struct.pack(">B", 6)
        + b"\x00" * 15
        + struct.pack(">IIII", nx, ny, 0, 0)
        + _s32(round(lat_ini * 1e6))
        + _s32(round(lon_ini_360 * 1e6))
        + struct.pack(">B", 0x30)
        + _s32(round(lat_fim * 1e6))
        + _s32(round(lon_fim * 1e6))
        + struct.pack(">IIB", round(passo * 1e6), round(passo * 1e6), 0x40)
    )
    sec3 = struct.pack(">IB", 5 + len(sec3_b), 3) + sec3_b
    tmpl40 = struct.pack(">BBBBBHBBIBIBIBI", param_cat, param_num, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 255, 0, 0)
    sec4 = struct.pack(">IBHH", 9 + len(tmpl40), 4, 0, 0) + tmpl40
    # escala_dec = 0 -> ref_val = valor em float32, quant = 0 -> Y = valor exato
    sec5_b = struct.pack(">IHfHHBB", npts, 0, float(valor), 0, 0, 16, 0)
    sec5 = struct.pack(">IB", 5 + len(sec5_b), 5) + sec5_b
    sec6 = struct.pack(">IBB", 6, 6, 255)
    sec7 = struct.pack(">IB", 5 + npts * 2, 7) + (b"\x00\x00" * npts)
    corpo = sec1 + sec3 + sec4 + sec5 + sec6 + sec7 + b"7777"
    return struct.pack(">4sHBBQ", b"GRIB", 0, 0, 2, 16 + len(corpo)) + corpo


def _gerar_wrf_rodada_real(
    n_tempos: int = 2,
) -> tuple[str, bytes, dict[int, bytes]]:
    """Gera `.ctl`, `.idx` binário GrADS v3 e arquivos `.grib2` multi-mensagem reais."""
    # Ordem no arquivo GRIB2: [PRMSL, GUST, HGT_1000, HGT_850, TMP2m, APCP, CAPE]
    # Ordem no .ctl (alfabética como no CPTEC): APCPsfc, CAPEsfc, GUSTsfc, HGTprs(2), PRMSLmsl, TMP2m
    ctl = "\n".join(
        [
            "dset ^WRF_cpt_07KM_2026122900_%y4%m2%d2%h2.grib2",
            "* comentário GrADS g2ctl",
            "",
            "index ^WRF_cpt_07KM_2026122900.idx",
            "ydef 2 linear -20.00 0.07",
            "xdef 2 linear 316.00 0.07",
            f"tdef {n_tempos} linear 00Z29Dec2026 1hr",
            "vars 6",
            "APCPsfc   0,1,0   0,1,8,1 ** surface Total Precipitation [kg/m^2]",
            "CAPEsfc   0,1,0   0,7,6 ** surface CAPE [J/kg]",
            "GUSTsfc   0,1,0   0,2,22 ** surface Wind Speed (Gust) [m/s]",
            "HGTprs    2,100   0,3,5 ** (1000 850) Geopotential Height [gpm]",
            "PRMSLmsl  0,101,0 0,3,1 ** MSLP [Pa]",
            "TMP2m     0,103,2 0,0,0 ** 2 m Temperature [K]",
            "ENDVARS",
        ]
    )
    n_regs = 7  # 1+1+1+2+1+1
    offsets_mat = np.zeros((n_tempos, n_regs, 2), dtype="<i4")
    arquivos: dict[int, bytes] = {}
    for t in range(n_tempos):
        apcp_val = float(t * 5.0)  # acumulado: t=0 -> 0.0, t=1 -> 5.0
        msgs = [
            ("PRMSLmsl", _gerar_grib2_campo(101300.0, param_cat=3, param_num=1)),
            ("GUSTsfc", _gerar_grib2_campo(12.5, param_cat=2, param_num=22)),
            ("HGT_1000", b"X" * 200_000),  # bloco isobárico grande pulado pelo Range!
            ("HGT_850", b"Y" * 200_000),
            ("TMP2m", _gerar_grib2_campo(295.15 + t, param_cat=0, param_num=0)),
            ("APCPsfc", _gerar_grib2_campo(apcp_val, param_cat=1, param_num=8)),
            ("CAPEsfc", _gerar_grib2_campo(1200.0, param_cat=7, param_num=6)),
        ]
        pos_por_nome: dict[str, int] = {}
        buf = bytearray()
        for nome, corpo in msgs:
            pos_por_nome[nome] = len(buf)
            buf.extend(corpo)
        arquivos[t] = bytes(buf)

        ordem_ctl = ["APCPsfc", "CAPEsfc", "GUSTsfc", "HGT_1000", "HGT_850", "PRMSLmsl", "TMP2m"]
        for r_idx, r_nome in enumerate(ordem_ctl):
            offsets_mat[t, r_idx, 0] = pos_por_nome[r_nome]
            offsets_mat[t, r_idx, 1] = 1

    hdr = struct.pack("<6i", 3, 0, n_regs, n_tempos, 1, 23530)
    idx_bytes = hdr + offsets_mat.tobytes()
    return ctl, idx_bytes, arquivos


def _gerar_monan_netcdf_real(
    temp_k: float,
    rainnc_mm: float,
    rainc_mm: float,
    *,
    comprimir: bool = False,
) -> bytes:
    """Gera NetCDF4/HDF5 chunked sem compressão fiel ao `MONAN_DIAG_G_POS_GFS_*.nc`."""
    buf = io.BytesIO()
    lats = np.array([-32.0, -31.0, -20.0, -19.0], dtype=np.float32)  # 4 linhas -> 2 chunks de 2
    lons = np.array([315.0, 316.0, 317.0, 318.0], dtype=np.float32)  # 4 cols -> 2 chunks de 2
    with h5py.File(buf, "w") as f:
        f.create_dataset("latitude", data=lats)
        f.create_dataset("longitude", data=lons)
        for var_nc, _ in VARIAVEIS_MONAN_ALVO:
            arr = np.full((1, 4, 4), 10.0, dtype=np.float32)
            if var_nc == "t2m":
                arr[:, :, :] = temp_k
            elif var_nc == "rainnc":
                arr[:, :, :] = rainnc_mm
            elif var_nc == "rainc":
                arr[:, :, :] = rainc_mm
            elif var_nc == "mslp":
                arr[:, :, :] = 101200.0
            f.create_dataset(
                var_nc,
                data=arr,
                chunks=(1, 2, 2),
                compression="gzip" if comprimir else None,
            )
    return buf.getvalue()


def test_parsers_ctl_idx_planejamento_range_e_deduplicacao_grade():
    ctl, idx_bytes, _ = _gerar_wrf_rodada_real(n_tempos=2)
    mapa = parsear_ctl_wrf(ctl)
    assert mapa["APCPsfc"] == 0
    assert mapa["HGTprs"] == 3
    assert mapa["PRMSLmsl"] == 5
    assert mapa["TMP2m"] == 6

    offsets = parsear_idx_wrf(idx_bytes)
    assert offsets.shape == (2, 7)

    # Planejamento deve pular o bloco isobárico de 400 KB em 2 ranges distintos!
    alvos = {k: mapa[k] for k in ("PRMSLmsl", "GUSTsfc", "TMP2m", "APCPsfc", "CAPEsfc")}
    ranges = planejar_ranges_wrf_passo(offsets[0], alvos, margem_fusao_bytes=65_536)
    assert len(ranges) == 2
    assert ranges[0][0] == 0
    assert ranges[1][1] is None  # último range vai até EOF

    # Erros Fail-Fast em CTL e IDX inválidos
    with pytest.raises(ValueError, match="ENDVARS"):
        parsear_ctl_wrf("dset ^x\n")
    with pytest.raises(ValueError, match="cabeçalho"):
        parsear_idx_wrf(b"curto")
    with pytest.raises(ValueError, match="incompatível"):
        parsear_idx_wrf(struct.pack("<6i", 3, 0, 5, 10, 1, 0) + b"\x00" * 16)

    # Deduplicação em grade arbitrária (ponto fora da grade ignorado e sem duplicar público)
    c_pub, c_cal = deduplicar_celulas_grade_eixos(
        [PontoProducao("publico", -20.0, -44.0), PontoProducao("publico", 60.0, -44.0)],
        [PontoProducao("calibracao", -20.0, -44.0), PontoProducao("calibracao", -19.93, -43.93)],
        np.array([-20.0, -19.93]),
        np.array([-44.0, -43.93]),
        "wrf7",
    )
    assert len(c_pub) == 1
    assert len(c_cal) == 1


def test_leitor_http_range_paginado_e_validacao_fail_fast_monan_comprimido():
    srv = ServidorHttpFake()
    nc_ok = _gerar_monan_netcdf_real(296.15, 2.0, 1.0, comprimir=False)
    nc_comp = _gerar_monan_netcdf_real(296.15, 2.0, 1.0, comprimir=True)
    srv.registrar("/ok.nc", nc_ok)
    srv.registrar("/comp.nc", nc_comp)

    import httpx

    with srv, httpx.Client() as cli:
        rf = LeitorHttpRangePaginado(cli, f"{srv.url_base}/ok.nc", tamanho_pagina=1024)
        assert rf.readable() and rf.seekable()
        assert rf.seek(0, io.SEEK_END) == len(nc_ok)
        assert rf.seek(-4, io.SEEK_CUR) == len(nc_ok) - 4
        assert rf.tell() == len(nc_ok) - 4
        assert rf.readinto(bytearray(0)) == 0
        assert rf.seek(0, io.SEEK_SET) == 0

        mapa = mapear_chunks_hdf5_monan_http(cli, f"{srv.url_base}/ok.nc", ("t2m",), 0, 3, 0, 3)
        assert mapa.tamanho_arquivo == len(nc_ok)
        assert len(mapa.chunks_por_var["t2m"]) == 4

        # Fail-Fast se CPTEC ativar compressão nos chunks HDF5
        with pytest.raises(ValueError, match="comprimido"):
            mapear_chunks_hdf5_monan_http(cli, f"{srv.url_base}/comp.nc", ("t2m",), 0, 3, 0, 3)


def test_coletar_wrf_7km_e_monan_10km_e_ciclo_completo_com_isolamento_e_erros():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()

    # Picos + pontos de calibração
    srv.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([("cipo", "Cipó", "S", "MG", -20.0, -44.0)]))
    srv.registrar(
        "/rest/v1/pontos_calibracao_privados?select=latitude,longitude&ativo=eq.true&limit=2000",
        json.dumps([{"latitude": -19.93, "longitude": -43.93}, {"latitude": -32.0, "longitude": -44.0}]).encode(),
        "application/json",
    )

    # WRF 7 km rodada 2026-12-29 00Z (2 passos: +00h e +01h)
    ctl, idx_b, grib_arqs = _gerar_wrf_rodada_real(n_tempos=2)
    base_wrf = "/wrf/2026/12/29/00"
    srv.registrar(f"{base_wrf}/WRF_cpt_07KM_2026122900.ctl", ctl.encode())
    srv.registrar(f"{base_wrf}/WRF_cpt_07KM_2026122900.idx", idx_b)
    srv.registrar(f"{base_wrf}/WRF_cpt_07KM_2026122900_2026122900.grib2", grib_arqs[0])
    srv.registrar(f"{base_wrf}/WRF_cpt_07KM_2026122900_2026122901.grib2", grib_arqs[1])

    # MONAN 10 km rodada 2026-12-29 00Z (2 passos: +00h e +03h; +03h com chuva 6+4=10 mm)
    base_mon = "/monan/2026/12/29/00"
    srv.registrar(
        f"{base_mon}/MONAN_DIAG_G_POS_GFS_2026122900_2026122900.00.00.x5898242L55.nc",
        _gerar_monan_netcdf_real(295.15, 0.0, 0.0),
    )
    srv.registrar(
        f"{base_mon}/MONAN_DIAG_G_POS_GFS_2026122900_2026122903.00.00.x5898242L55.nc",
        _gerar_monan_netcdf_real(298.15, 6.0, 4.0),
    )

    with srv:
        cfg = ConfiguracaoColetaCptec(
            cliente_r2=r2,
            url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
            supabase_url=srv.url_base,
            supabase_secret_key="sb_secret_fake",
            url_wrf_pos=f"{srv.url_base}/wrf",
            url_monan_brutos=f"{srv.url_base}/monan",
            horizonte_wrf_horas=1,
            horizonte_monan_00z_horas=3,
            horizonte_monan_12z_horas=3,
            atraso_retry_s=0.01,
            agora=datetime(2026, 12, 29, 7, 30, tzinfo=UTC),
        )
        res1 = asyncio.run(executar_ciclo_cptec_modelos(cfg))
        # Segunda execução com mesmo horário é 100% idempotente
        res2 = asyncio.run(executar_ciclo_cptec_modelos(cfg))

        # Rodada futura ausente (404), parcial (.idx ausente / último passo MONAN ausente),
        # somente público (sem calibração) e pontos fora da grade
        srv.registrar("/wrf/2026/12/31/00/WRF_cpt_07KM_2026123100.ctl", ctl.encode())
        srv.registrar(
            "/monan/2026/12/31/00/MONAN_DIAG_G_POS_GFS_2026123100_2026123100.00.00.x5898242L55.nc",
            _gerar_monan_netcdf_real(295.15, 0.0, 0.0),
        )
        res_wrf_404 = asyncio.run(
            coletar_rodada_cptec_wrf_7km(
                date(2026, 12, 30),
                [PontoProducao("publico", -20.0, -44.0)],
                [],
                r2,
                horizonte_horas=1,
                url_base=f"{srv.url_base}/wrf",
                atraso_retry_s=0.01,
            )
        )
        res_wrf_idx_404 = asyncio.run(
            coletar_rodada_cptec_wrf_7km(
                date(2026, 12, 31),
                [PontoProducao("publico", -20.0, -44.0)],
                [],
                r2,
                horizonte_horas=1,
                url_base=f"{srv.url_base}/wrf",
                atraso_retry_s=0.01,
            )
        )
        res_wrf_fora = asyncio.run(
            coletar_rodada_cptec_wrf_7km(
                date(2026, 12, 29),
                [PontoProducao("publico", 60.0, -44.0)],
                [],
                ClienteR2Fake(),
                horizonte_horas=1,
                url_base=f"{srv.url_base}/wrf",
                atraso_retry_s=0.01,
            )
        )
        res_wrf_so_pub = asyncio.run(
            coletar_rodada_cptec_wrf_7km(
                date(2026, 12, 29),
                [PontoProducao("publico", -20.0, -44.0)],
                [],
                ClienteR2Fake(),
                horizonte_horas=1,
                url_base=f"{srv.url_base}/wrf",
                atraso_retry_s=0.01,
            )
        )
        res_mon_404 = asyncio.run(
            coletar_rodada_cptec_monan_10km(
                date(2026, 12, 30),
                0,
                [PontoProducao("publico", -20.0, -44.0)],
                [],
                r2,
                horizonte_horas=3,
                url_base=f"{srv.url_base}/monan",
                atraso_retry_s=0.01,
            )
        )
        res_mon_parcial = asyncio.run(
            coletar_rodada_cptec_monan_10km(
                date(2026, 12, 31),
                0,
                [PontoProducao("publico", -20.0, -44.0)],
                [],
                r2,
                horizonte_horas=3,
                url_base=f"{srv.url_base}/monan",
                atraso_retry_s=0.01,
            )
        )
        res_mon_fora = asyncio.run(
            coletar_rodada_cptec_monan_10km(
                date(2026, 12, 29),
                0,
                [PontoProducao("publico", 60.0, -44.0)],
                [],
                ClienteR2Fake(),
                horizonte_horas=3,
                url_base=f"{srv.url_base}/monan",
                atraso_retry_s=0.01,
            )
        )

    assert res1["wrf_7km"]["status"] == "ok"  # type: ignore[index]
    assert res1["monan_10km"]["status"] == "ok"  # type: ignore[index]
    assert res2["wrf_7km"]["status"] == "ja_coletada"  # type: ignore[index]
    assert res2["monan_10km"]["status"] == "ja_coletada"  # type: ignore[index]
    assert res_wrf_404["status"] == "aguardando_rodada"
    assert res_wrf_idx_404["status"] == "aguardando_rodada"
    assert res_wrf_fora["status"] == "sem_pontos"
    assert res_wrf_so_pub["status"] == "ok" and len(res_wrf_so_pub["chaves"]) == 1  # type: ignore[arg-type]
    assert res_mon_404["status"] == "aguardando_rodada"
    assert res_mon_parcial["status"] == "aguardando_rodada"
    assert res_mon_fora["status"] == "sem_pontos"

    # Valida que WRF usou HTTP Range e nunca baixou o arquivo completo de 400+ KB
    reqs_wrf_grib = [r for r in srv.requisicoes if r[1].endswith(".grib2")]
    assert reqs_wrf_grib and all(r[2] is not None and r[2].startswith("bytes=") for r in reqs_wrf_grib)

    # Verifica isolamento publico vs calibracao e diferenciação de chuva acumulada
    df_wrf_pub = pl.read_parquet(
        io.BytesIO(r2.baixar_objeto("v2/previsoes/cptec/ano=2026/mes=12/dia=29/cptec_wrf_7km_20261229T000000Z.parquet") or b"")
    )
    df_wrf_cal = pl.read_parquet(
        io.BytesIO(r2.baixar_objeto("v2/calibracao/previsoes/cptec/ano=2026/mes=12/dia=29/cptec_wrf_7km_20261229T000000Z.parquet") or b"")
    )
    assert df_wrf_pub.height == 2 and df_wrf_cal.height == 2
    assert df_wrf_pub.sort("lead_hours")["chuva_mm"].to_list() == pytest.approx([0.0, 5.0], abs=0.05)
    assert df_wrf_pub.sort("lead_hours")["temp_2m_c"].to_list() == pytest.approx([22.0, 23.0], abs=0.05)
    assert float(df_wrf_pub["pressao_msl_hpa"][0]) == pytest.approx(1013.0, abs=0.2)

    df_mon_pub = pl.read_parquet(
        io.BytesIO(r2.baixar_objeto("v2/previsoes/cptec/ano=2026/mes=12/dia=29/cptec_monan_10km_20261229T000000Z.parquet") or b"")
    )
    df_mon_cal = pl.read_parquet(
        io.BytesIO(r2.baixar_objeto("v2/calibracao/previsoes/cptec/ano=2026/mes=12/dia=29/cptec_monan_10km_20261229T000000Z.parquet") or b"")
    )
    # No MONAN (grade teste 1°), (-19.93,-43.93) cai na mesma célula pública (-20,-44) e é deduplicado;
    # sobra apenas (-32,-44) em calibracao (1 célula x 2 leads = 2 linhas).
    assert df_mon_pub.height == 2 and df_mon_cal.height == 2
    mon_ord = df_mon_pub.sort("lead_hours")
    assert mon_ord["chuva_estratiforme_mm"].to_list() == pytest.approx([0.0, 6.0], abs=1e-4)
    assert mon_ord["chuva_convectiva_mm"].to_list() == pytest.approx([0.0, 4.0], abs=1e-4)
    assert mon_ord["chuva_mm"].to_list() == pytest.approx([0.0, 10.0], abs=1e-4)
    assert mon_ord["temp_2m_c"].to_list() == pytest.approx([22.0, 25.0], abs=1e-3)
    assert float(mon_ord["pressao_msl_hpa"][0]) == pytest.approx(1012.0, abs=1e-2)

    estado = ler_json_r2(r2, CHAVE_ESTADO_COLETA_CPTEC)
    assert estado is not None
    assert estado["ultima_rodada_wrf_7km"] == "2026122900"
    assert estado["ultima_rodada_monan_10km"] == "2026122900"


def test_ciclo_cptec_sem_pontos_e_falha_isolada_por_modelo():
    srv = ServidorHttpFake()
    srv.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([]))
    with srv:
        res_v = asyncio.run(
            executar_ciclo_cptec_modelos(
                ConfiguracaoColetaCptec(
                    cliente_r2=ClienteR2Fake(),
                    url_indice_picos=f"{srv.url_base}/v4/indice.binarypb",
                    url_wrf_pos=f"{srv.url_base}/wrf",
                    url_monan_brutos=f"{srv.url_base}/monan",
                    agora=datetime(2026, 12, 29, 18, 30, tzinfo=UTC),
                )
            )
        )
    assert res_v["status"] == "sem_pontos"

    # Falha 500 isolada em ambos modelos é registrada sem derrubar o salvamento do estado
    srv2 = ServidorHttpFake()
    srv2.registrar("/v4/indice.binarypb", gerar_indice_binarypb_bytes([("p", "P", "BH", "MG", -20.0, -44.0)]))
    srv2.programar_falhas("/wrf/2026/12/29/00/WRF_cpt_07KM_2026122900.ctl", [500, 500, 500, 500, 500])
    srv2.programar_falhas(
        "/monan/2026/12/29/12/MONAN_DIAG_G_POS_GFS_2026122912_2026122912.00.00.x5898242L55.nc",
        [500, 500, 500, 500, 500],
    )
    with srv2:
        res_err = asyncio.run(
            executar_ciclo_cptec_modelos(
                ConfiguracaoColetaCptec(
                    cliente_r2=ClienteR2Fake(),
                    url_indice_picos=f"{srv2.url_base}/v4/indice.binarypb",
                    url_wrf_pos=f"{srv2.url_base}/wrf",
                    url_monan_brutos=f"{srv2.url_base}/monan",
                    horizonte_wrf_horas=1,
                    horizonte_monan_12z_horas=3,
                    atraso_retry_s=0.01,
                    agora=datetime(2026, 12, 29, 18, 30, tzinfo=UTC),
                )
            )
        )
        # Antes das 06:00 UTC seleciona rodada de ontem (00Z WRF e 12Z MONAN)
        res_madrugada = asyncio.run(
            executar_ciclo_cptec_modelos(
                ConfiguracaoColetaCptec(
                    cliente_r2=ClienteR2Fake(),
                    url_indice_picos=f"{srv2.url_base}/v4/indice.binarypb",
                    url_wrf_pos=f"{srv2.url_base}/wrf",
                    url_monan_brutos=f"{srv2.url_base}/monan",
                    horizonte_wrf_horas=1,
                    horizonte_monan_12z_horas=3,
                    atraso_retry_s=0.01,
                    agora=datetime(2026, 12, 29, 3, 0, tzinfo=UTC),
                )
            )
        )
    assert len(res_err["erros"]) == 2  # type: ignore[arg-type]
    assert res_madrugada["wrf_7km"]["rodada"] == "2026122800"  # type: ignore[index]
    assert res_madrugada["monan_10km"]["rodada"] == "2026122812"  # type: ignore[index]
