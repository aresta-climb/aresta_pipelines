# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes contratuais do `ServidorHttpFake` e dos geradores de fixtures binárias reais."""

from __future__ import annotations

import httpx
import numpy as np
import pytest
from omfiles import OmFileReader

from aresta_pipelines.coletores.weathernext3_gcs import INNER_X, INNER_Y, SHARD_T
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_arquivo_om_bytes,
    gerar_chunk_pardig_zstd,
    gerar_coordinates_om_bytes,
    gerar_grib2_inpe_merge_bytes,
    gerar_indice_binarypb_bytes,
    gerar_json_cemaden_bytes,
    gerar_netcdf_glm_bytes,
    gerar_netcdf_mogreps_bytes,
    gerar_shard_weathernext_zarr,
    gerar_xml_list_bucket_s3,
    gerar_xml_list_keys_s3,
    gerar_zip_inmet_bytes,
)


def test_servidor_http_fake_suporta_get_head_range_sufixo_404_e_falhas_programadas():
    srv = ServidorHttpFake()
    with pytest.raises(RuntimeError):
        _ = srv.url_base

    srv.registrar("/arquivo.bin", b"0123456789abcdef")
    srv.programar_falhas("/arquivo.bin", [503])

    with srv:
        with httpx.Client() as cli:
            r_falha = cli.get(f"{srv.url_base}/arquivo.bin")
            assert r_falha.status_code == 503

            r_head = cli.head(f"{srv.url_base}/arquivo.bin")
            assert r_head.status_code == 200
            assert r_head.headers["content-length"] == "16"

            r_full = cli.get(f"{srv.url_base}/arquivo.bin", headers={"X-Teste-Header": "valor-ok"})
            assert r_full.status_code == 200
            assert r_full.content == b"0123456789abcdef"

            r_range = cli.get(f"{srv.url_base}/arquivo.bin", headers={"Range": "bytes=2-5"})
            assert r_range.status_code == 206
            assert r_range.content == b"2345"

            r_aberto = cli.get(f"{srv.url_base}/arquivo.bin", headers={"Range": "bytes=12-"})
            assert r_aberto.status_code == 206
            assert r_aberto.content == b"cdef"

            r_suf = cli.get(f"{srv.url_base}/arquivo.bin", headers={"Range": "bytes=-4"})
            assert r_suf.status_code == 206
            assert r_suf.content == b"cdef"

            r_404 = cli.get(f"{srv.url_base}/nao_existe")
            assert r_404.status_code == 404

            srv.programar_respostas(
                "/limite",
                [(429, b'{"error":true,"reason":"Minutely API request limit exceeded"}', {"Retry-After": "65"})],
            )
            r_429 = cli.get(f"{srv.url_base}/limite")
            assert r_429.status_code == 429
            assert r_429.headers["retry-after"] == "65"
            assert b"Minutely" in r_429.content

            srv.registrar("/post-teste", b'{"ok":true}', "application/json")
            r_post = cli.post(f"{srv.url_base}/post-teste", content=b"payload-teste")
            assert r_post.status_code == 200

    assert len(srv.requisicoes) == 9
    assert len(srv.cabecalhos_requisicoes) == 9
    assert srv.corpos_post == [("/post-teste", b"payload-teste")]
    assert any(
        path == "/arquivo.bin" and hdrs.get("x-teste-header") == "valor-ok"
        for path, hdrs in srv.cabecalhos_requisicoes
    )


def test_geradores_de_fixtures_binarias_reais_produzem_formatos_validos(tmp_path):
    # .om array e coordinates.om
    om_bytes = gerar_arquivo_om_bytes(np.ones((2, 2, 3), dtype=np.float32) * 2.5, chunks=[1, 2, 3])
    p_om = tmp_path / "a.om"
    p_om.write_bytes(om_bytes)
    with OmFileReader.from_path(str(p_om)) as r:
        assert r.shape == (2, 2, 3)

    coords_bytes = gerar_coordinates_om_bytes([-15.8, -19.9], [-47.9, -43.9])
    p_c = tmp_path / "coords.om"
    p_c.write_bytes(coords_bytes)
    with OmFileReader.from_path(str(p_c)) as rc:
        assert rc.get_child_by_name("lat").shape == (1, 2)

    # Demais geradores
    assert len(gerar_indice_binarypb_bytes([("id1", "P", "BH", "MG", -19.9, -43.9)], incluir_extras_wire=True)) > 10
    assert len(gerar_zip_inmet_bytes({"a.CSV": "ok"})) > 10
    assert b"estacoes(" in gerar_json_cemaden_bytes([{"idestacao": 1}])
    assert b"ListBucketResult" in gerar_xml_list_bucket_s3(["data_run/m/2026/12/20/0000Z/"])
    assert b"<Key>a.nc</Key>" in gerar_xml_list_keys_s3(["a.nc"])
    assert len(gerar_netcdf_glm_bytes(841492800.0, [(-19.9, -43.9, 6000, 100, 50, 0)])) > 100
    assert (
        len(
            gerar_netcdf_mogreps_bytes(
                "air_temperature",
                np.full((2, 2, 2), 295.0, dtype=np.float32),
                np.array([-20.0, -19.0], dtype=np.float32),
                np.array([-44.0, -43.0], dtype=np.float32),
            )
        )
        > 100
    )
    assert gerar_grib2_inpe_merge_bytes(np.array([[0.0, 2.5]], dtype=np.float64)).startswith(b"GRIB")
    assert len(gerar_chunk_pardig_zstd({(700, 3160): 0.01})) > 10
    shard = gerar_shard_weathernext_zarr({0: np.ones((SHARD_T, INNER_Y, INNER_X), dtype=np.float32)})
    assert len(shard) > 1156
