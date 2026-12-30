# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Micro-servidor HTTP local determinístico (`127.0.0.1`) e geradores de fixtures binárias reais.

Biblioteca exclusiva para testes (`test-only`): implementa `GET`, `HEAD`, `Range: bytes=ini-fim`,
`Range: bytes=-sufixo`, injeção determinística de status HTTP transitórios (ex.: `503` → `200`) e
geradores de artefatos reais (`.om`, Zarr v3 `sharding_indexed`, PARDIG `zstd`, `2026.zip`,
`indice.binarypb`, `311_24.json`).
"""

from __future__ import annotations

import io
import json
import struct
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import h5py
import numcodecs.blosc as blosc
import numpy as np
import zstandard as zstd
from omfiles import OmFileWriter

from aresta_pipelines.coletores.pardig_nrt import PARDIG_TOTAL_LATS, PARDIG_TOTAL_LONS
from aresta_pipelines.coletores.weathernext3_gcs import (
    INNER_X,
    INNER_Y,
    MISSING_SENTINEL,
    SHARD_T,
    TOTAL_INNER,
)


def codificar_varint(n: int) -> bytes:
    """Codifica inteiro sem sinal no formato varint do Protobuf."""
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _campo_wire_bytes(num: int, payload: bytes) -> bytes:
    return codificar_varint((num << 3) | 2) + codificar_varint(len(payload)) + payload


def _campo_wire_varint(num: int, valor: int) -> bytes:
    return codificar_varint((num << 3) | 0) + codificar_varint(valor)


def gerar_indice_binarypb_bytes(
    picos: list[tuple[str, str, str, str, float, float]],
    incluir_extras_wire: bool = False,
) -> bytes:
    """Gera bytes Protobuf reais compatíveis com `aresta.Indice` (`indice.binarypb`)."""
    partes: list[bytes] = []
    if incluir_extras_wire:
        partes.append(_campo_wire_varint(99, 1))
        partes.append(codificar_varint((98 << 3) | 1) + b"\x00" * 8)
        partes.append(codificar_varint((97 << 3) | 5) + b"\x00" * 4)
        # Croqui sem coordenada para validar descarte limpo
        partes.append(_campo_wire_bytes(2, _campo_wire_bytes(1, b"sem_coord")))

    for croqui_id, nome, cidade, uf, lat, lon in picos:
        lat_e7 = round(lat * 1e7)
        lon_e7 = round(lon * 1e7)
        zz_lat = (lat_e7 << 1) ^ (lat_e7 >> 31)
        zz_lon = (lon_e7 << 1) ^ (lon_e7 >> 31)
        coord = _campo_wire_varint(1, zz_lat) + _campo_wire_varint(2, zz_lon)
        resumo = (
            _campo_wire_bytes(1, croqui_id.encode("utf-8"))
            + _campo_wire_bytes(2, nome.encode("utf-8"))
            + _campo_wire_bytes(14, cidade.encode("utf-8"))
            + _campo_wire_bytes(15, uf.encode("utf-8"))
            + _campo_wire_bytes(10, coord)
        )
        partes.append(_campo_wire_bytes(2, resumo))
    return b"".join(partes)


def gerar_zip_inmet_bytes(arquivos_csv: dict[str, str]) -> bytes:
    """Cria um ZIP em memória no formato oficial do `2026.zip` do INMET (Latin-1)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for nome, conteudo in arquivos_csv.items():
            zf.writestr(nome, conteudo.encode("latin-1"))
    return buf.getvalue()


def gerar_json_cemaden_bytes(estacoes: list[dict[str, object]]) -> bytes:
    """Gera o payload JSONP `estacoes([...])` fiel ao endpoint `311_24.json` do CEMADEN."""
    corpo = json.dumps([{"atualizado": "2026-12-27 12:00:00 UTC", "estacao": estacoes}])
    return f"estacoes({corpo})".encode()


def gerar_arquivo_om_bytes(
    arr: np.ndarray,
    chunks: list[int],
    scale_factor: float = 100.0,
) -> bytes:
    """Gera um arquivo `.om` real em bytes usando o `OmFileWriter` oficial."""
    with tempfile.TemporaryDirectory() as tmp:
        arq = Path(tmp) / "dados.om"
        w = OmFileWriter(str(arq))
        v = w.write_array(arr.astype(np.float32), chunks=chunks, scale_factor=scale_factor)
        w.close(v)
        return arq.read_bytes()


def gerar_coordinates_om_bytes(lats: list[float], lons: list[float]) -> bytes:
    """Gera um `coordinates.om` hierárquico (`lat`, `lon`) idêntico ao do DWD ICON Native."""
    with tempfile.TemporaryDirectory() as tmp:
        arq = Path(tmp) / "coordinates.om"
        w = OmFileWriter(str(arq))
        a_lat = np.array([lats], dtype=np.float32)
        a_lon = np.array([lons], dtype=np.float32)
        v_lat = w.write_array(a_lat, chunks=[1, len(lats)], scale_factor=1000.0, name="lat")
        v_lon = w.write_array(a_lon, chunks=[1, len(lons)], scale_factor=1000.0, name="lon")
        grp = w.write_group(name="root", children=[v_lat, v_lon])
        w.close(grp)
        return arq.read_bytes()


def gerar_xml_list_bucket_s3(prefixos: list[str]) -> bytes:
    """Gera XML `ListBucketResult` fiel ao S3 da AWS para listagem com `delimiter=/`."""
    itens = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixos)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{itens}</ListBucketResult>"
    ).encode()


def gerar_xml_list_keys_s3(chaves: list[str]) -> bytes:
    """Gera XML `ListBucketResult` fiel ao S3 da AWS com `<Contents><Key>`."""
    itens = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in chaves)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{itens}</ListBucketResult>"
    ).encode()


def gerar_netcdf_glm_bytes(
    product_time_j2000_s: float,
    flashes: list[tuple[float, float, int, int, int, int]],
) -> bytes:
    """Gera um NetCDF4/HDF5 real fiel ao `OR_GLM-L2-LCFA_G19_*.nc` da NOAA.

    Cada item de `flashes` é `(lat, lon, offset_u16, energia_u16, area_u16, quality_flag_u16)`.
    """
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f.create_dataset("product_time", data=np.float64(product_time_j2000_s))
        n = len(flashes)
        f.create_dataset("flash_lat", data=np.array([x[0] for x in flashes], dtype=np.float32))
        f.create_dataset("flash_lon", data=np.array([x[1] for x in flashes], dtype=np.float32))
        ds_off = f.create_dataset(
            "flash_time_offset_of_first_event",
            data=np.array([x[2] for x in flashes], dtype=np.uint16).view(np.int16),
        )
        ds_off.attrs["_Unsigned"] = "true"
        ds_off.attrs["scale_factor"] = np.array([0.001], dtype=np.float32)
        ds_off.attrs["add_offset"] = np.array([-5.0], dtype=np.float32)

        ds_en = f.create_dataset(
            "flash_energy",
            data=np.array([x[3] for x in flashes], dtype=np.uint16).view(np.int16),
        )
        ds_en.attrs["_Unsigned"] = "true"
        ds_en.attrs["scale_factor"] = np.array([1e-15], dtype=np.float32)
        ds_en.attrs["add_offset"] = np.array([0.0], dtype=np.float32)

        ds_ar = f.create_dataset(
            "flash_area",
            data=np.array([x[4] for x in flashes], dtype=np.uint16).view(np.int16),
        )
        ds_ar.attrs["_Unsigned"] = "true"
        ds_ar.attrs["scale_factor"] = np.array([1e5], dtype=np.float32)
        ds_ar.attrs["add_offset"] = np.array([0.0], dtype=np.float32)

        ds_qf = f.create_dataset(
            "flash_quality_flag",
            data=np.array([x[5] for x in flashes], dtype=np.uint16).view(np.int16),
        )
        ds_qf.attrs["_Unsigned"] = "true"
        assert ds_qf.shape == (n,)
    return buf.getvalue()


def gerar_netcdf_mogreps_bytes(
    nome_variavel: str,
    dados_3d: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> bytes:
    """Gera um NetCDF4/HDF5 fiel ao Met Office MOGREPS-G (`(realization, latitude, longitude)`)."""
    arr = np.asarray(dados_3d, dtype=np.float32)
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f.create_dataset("realization", data=np.arange(arr.shape[0], dtype=np.int32))
        f.create_dataset("latitude", data=np.asarray(lats, dtype=np.float32))
        f.create_dataset("longitude", data=np.asarray(lons, dtype=np.float32))
        f.create_dataset(nome_variavel, data=arr, compression="gzip")
    return buf.getvalue()


def gerar_chunk_pardig_zstd(celulas_taxa_mh: dict[tuple[int, int], float]) -> bytes:
    """Gera um chunk global `1801 × 3600` float32 comprimido em `zstd` fiel ao PARDIG-NRT."""
    grade = np.zeros((PARDIG_TOTAL_LATS, PARDIG_TOTAL_LONS), dtype="<f4")
    for (iy, ix), taxa in celulas_taxa_mh.items():
        grade[iy, ix] = np.float32(taxa)
    return zstd.ZstdCompressor(level=1).compress(grade.tobytes())


def gerar_grib2_inpe_merge_bytes(
    valores_2d: np.ndarray,
    lat_ini: float = -20.05,
    lon_ini_360: float = 315.95,
    passo: float = 0.1,
    ano: int = 2026,
    mes: int = 12,
    dia: int = 20,
    hora: int = 18,
    param_cat: int = 15,
    param_num: int = 5,
    disciplina: int = 0,
) -> bytes:
    """Gera mensagem GRIB2 WMO (Template 3.0 + 4.0 + 5.0 16 bits) fiel ao CPTEC/INPE MERGE."""
    arr = np.asarray(valores_2d, dtype=np.float64)
    ny, nx = arr.shape
    npts = ny * nx
    lat_fim = lat_ini + (ny - 1) * passo
    lon_fim = lon_ini_360 + (nx - 1) * passo

    def _s32_grib(v: int) -> bytes:
        return struct.pack(">I", (1 << 31) | abs(v)) if v < 0 else struct.pack(">I", v)

    sec1_body = struct.pack(
        ">HHBBBHBBBBBBB", 46, 0, 2, 0, 1, ano, mes, dia, hora, 0, 0, 0, 0
    )
    sec1 = struct.pack(">IB", 5 + len(sec1_body), 1) + sec1_body

    sec3_body = (
        struct.pack(">BIBBH", 0, npts, 0, 0, 0)
        + struct.pack(">B", 6)
        + b"\x00" * 15
        + struct.pack(">IIII", nx, ny, 0, 0)
        + _s32_grib(round(lat_ini * 1e6))
        + _s32_grib(round(lon_ini_360 * 1e6))
        + struct.pack(">B", 0x30)
        + _s32_grib(round(lat_fim * 1e6))
        + _s32_grib(round(lon_fim * 1e6))
        + struct.pack(">IIB", round(passo * 1e6), round(passo * 1e6), 0x40)
    )
    sec3 = struct.pack(">IB", 5 + len(sec3_body), 3) + sec3_body

    tmpl40 = struct.pack(
        ">BBBBBHBBIBIBIBI",
        param_cat, param_num, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 255, 0, 0,
    )
    sec4 = struct.pack(">IBHH", 9 + len(tmpl40), 4, 0, 0) + tmpl40

    ref_val = float(np.min(arr))
    escala_dec = 2
    quant = np.rint((arr - ref_val) * (10**escala_dec)).astype(">u2")
    sec5_body = struct.pack(">IHfHHBB", npts, 0, ref_val * (10**escala_dec), 0, escala_dec, 16, 0)
    sec5 = struct.pack(">IB", 5 + len(sec5_body), 5) + sec5_body

    sec6 = struct.pack(">IBB", 6, 6, 255)
    dados_bin = quant.tobytes()
    sec7 = struct.pack(">IB", 5 + len(dados_bin), 7) + dados_bin
    corpo = sec1 + sec3 + sec4 + sec5 + sec6 + sec7 + b"7777"
    sec0 = struct.pack(">4sHBBQ", b"GRIB", 0, disciplina, 2, 16 + len(corpo))
    return sec0 + corpo


def gerar_shard_weathernext_zarr(
    chunks_por_indice: dict[int, np.ndarray],
) -> bytes:
    """Gera um shard Zarr v3 `sharding_indexed` (`72` inner chunks + índice little-endian + CRC)."""
    corpo = bytearray()
    tabela = [MISSING_SENTINEL] * (TOTAL_INNER * 2)
    for ic_idx, arr in sorted(chunks_por_indice.items()):
        assert arr.shape == (SHARD_T, INNER_Y, INNER_X)
        comprimido = blosc.compress(
            np.ascontiguousarray(arr, dtype="<f4").tobytes(),
            typesize=4,
            cname=b"zstd",
            clevel=1,
        )
        offset = len(corpo)
        corpo.extend(comprimido)
        tabela[2 * ic_idx] = offset
        tabela[2 * ic_idx + 1] = len(comprimido)
    indice = struct.pack("<" + "QQ" * TOTAL_INNER, *tabela)
    crc_placeholder = b"\x00\x00\x00\x00"
    return bytes(corpo) + indice + crc_placeholder


class ServidorHttpFake:
    """Servidor HTTP local (`127.0.0.1:0`) determinístico com suporte completo a HTTP Range."""

    def __init__(self) -> None:
        self._rotas: dict[str, tuple[bytes, str]] = {}
        self._falhas_fila: dict[str, list[int]] = {}
        self._respostas_fila: dict[str, list[tuple[int, bytes, dict[str, str]]]] = {}
        self._requisicoes: list[tuple[str, str, str | None]] = []
        self._cabecalhos_requisicoes: list[tuple[str, dict[str, str]]] = []
        self._corpos_post: list[tuple[str, bytes]] = []
        self._servidor: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def registrar(self, caminho: str, conteudo: bytes, content_type: str = "application/octet-stream") -> None:
        """Registra um recurso estático servido em `caminho` (incluindo query string se houver)."""
        self._rotas[caminho] = (conteudo, content_type)

    def programar_falhas(self, caminho: str, codigos_status: list[int]) -> None:
        """Programa uma fila de códigos HTTP de falha (ex.: `[503]`) antes de responder normalmente."""
        self._falhas_fila[caminho] = list(codigos_status)

    def programar_respostas(
        self,
        caminho: str,
        respostas: list[tuple[int, bytes, dict[str, str]]],
    ) -> None:
        """Programa respostas completas `(status, corpo_bytes, cabecalhos)` antes do recurso estático."""
        self._respostas_fila[caminho] = list(respostas)

    @property
    def requisicoes(self) -> list[tuple[str, str, str | None]]:
        """Histórico imutável de `(metodo, path, range_header)` recebidos pelo servidor."""
        return list(self._requisicoes)

    @property
    def cabecalhos_requisicoes(self) -> list[tuple[str, dict[str, str]]]:
        """Histórico imutável de `(path, cabecalhos_minusculos)` recebidos pelo servidor."""
        return list(self._cabecalhos_requisicoes)

    @property
    def corpos_post(self) -> list[tuple[str, bytes]]:
        """Histórico imutável de `(path, corpo_bytes)` recebidos via `POST`."""
        return list(self._corpos_post)

    @property
    def url_base(self) -> str:
        """Retorna `http://127.0.0.1:<porta>` enquanto o servidor estiver ativo."""
        if self._servidor is None:
            raise RuntimeError("ServidorHttpFake não foi iniciado.")
        host, porta = self._servidor.server_address
        return f"http://{host}:{porta}"

    def __enter__(self) -> ServidorHttpFake:
        dono = self

        class Manipulador(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:  # pragma: no cover
                return

            def _responder(self, apenas_cabecalho: bool) -> None:
                rng = self.headers.get("Range")
                chave = self.path
                chave_dec = unquote(self.path)
                dono._requisicoes.append((self.command, chave, rng))
                dono._cabecalhos_requisicoes.append(
                    (chave, {k.lower(): v for k, v in self.headers.items()})
                )

                fila = dono._falhas_fila.get(chave) or dono._falhas_fila.get(chave_dec)
                if fila:
                    codigo = fila.pop(0)
                    if codigo == 0:
                        self.close_connection = True
                        return
                    self.send_response(codigo)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                fila_resp = dono._respostas_fila.get(chave) or dono._respostas_fila.get(chave_dec)
                if fila_resp:
                    codigo, corpo, cab_extra = fila_resp.pop(0)
                    self.send_response(codigo)
                    for k_cab, v_cab in cab_extra.items():
                        self.send_header(k_cab, v_cab)
                    self.send_header("Content-Length", str(len(corpo)))
                    self.end_headers()
                    if not apenas_cabecalho:
                        self.wfile.write(corpo)
                    return

                item = dono._rotas.get(chave) or dono._rotas.get(chave_dec)
                if item is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                dados, ctype = item
                total = len(dados)
                if rng and rng.startswith("bytes="):
                    espec = rng[len("bytes=") :]
                    if espec.startswith("-"):
                        sufixo = int(espec[1:])
                        ini = max(0, total - sufixo)
                        fim = total - 1
                    else:
                        p_ini, p_fim = espec.split("-", 1)
                        ini = int(p_ini)
                        fim = int(p_fim) if p_fim else total - 1
                    fatia = dados[ini : fim + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Range", f"bytes {ini}-{fim}/{total}")
                    self.send_header("Content-Length", str(len(fatia)))
                    self.end_headers()
                    if not apenas_cabecalho:
                        self.wfile.write(fatia)
                    return

                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                if not apenas_cabecalho:
                    self.wfile.write(dados)

            def do_GET(self) -> None:
                self._responder(apenas_cabecalho=False)

            def do_HEAD(self) -> None:
                self._responder(apenas_cabecalho=True)

            def do_POST(self) -> None:
                tam = int(self.headers.get("Content-Length", "0"))
                corpo = self.rfile.read(tam)
                dono._corpos_post.append((self.path, corpo))
                self._responder(apenas_cabecalho=False)

        self._servidor = ThreadingHTTPServer(("127.0.0.1", 0), Manipulador)
        self._thread = threading.Thread(target=self._servidor.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._servidor is not None:
            self._servidor.shutdown()
            self._servidor.server_close()
            self._servidor = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
