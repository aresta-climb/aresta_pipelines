# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletores contínuos de produção dos modelos regionais/globais do CPTEC/INPE para o R2 v2.

Implementa leitura cirúrgica via HTTP `Range` (`206 Partial Content`) reduzindo em até `99,4%`
o tráfego de rede no GitHub Actions sem abrir mão de validação rigorosa (Fail-Fast):
- **CPTEC/INPE WRF 7 km (`00Z`, 0..168 h, passo 1 h):** lê `WRF_cpt_07KM_*.ctl` + `.idx` binário
  GrADS v3 (`94 KB`) e baixa apenas as mensagens GRIB2 de superfície/convecção via ranges fundidos,
  decodificando em memória com `gribberish` (Rust) e diferenciando `APCP` acumulado;
- **CPTEC/INPE MONAN 10 km (`00Z` 0..168 h / `12Z` 0..120 h, passo 3 h):** lê o mapa de chunks HDF5
  uma única vez no arquivo `+00h` (~`0,5 s`, `1 MB`) e extrai apenas as linhas sub-chunk do Brasil
  (`~30 MB/passo` vs `5,44 GB` completo) para `16` variáveis de superfície e índices de tempestade.
"""

from __future__ import annotations

import asyncio
import io
import struct
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import gribberish
import h5py
import httpx
import numpy as np
import polars as pl

from aresta_pipelines.coletores.http_resiliente import requisitar_com_retry
from aresta_pipelines.configuracao import (
    URL_CPTEC_MONAN_10KM,
    URL_CPTEC_WRF_7KM_POS,
    URL_INDICE_PICOS,
)
from aresta_pipelines.producao.pontos_producao import (
    CelulaProducao,
    PontoProducao,
    carregar_picos_publicos_http,
    carregar_pontos_calibracao_supabase,
)
from aresta_pipelines.producao.r2_sigv4 import (
    CHAVE_ESTADO_COLETA_CPTEC,
    InterfaceClienteR2,
    ler_json_r2,
    relatar_erro_sentry,
    salvar_json_r2,
)

SERVICO_SENTRY_CPTEC = "aresta-pipelines-cptec-modelos"

VARIAVEIS_WRF_CTL_ALVO: dict[str, str] = {
    "PRMSLmsl": "pressao_msl_hpa",
    "GUSTsfc": "rajada_10m_ms",
    "PRESsfc": "pressao_superficie_hpa",
    "TMP2m": "temp_2m_c",
    "DPT2m": "ponto_orvalho_2m_c",
    "RH2m": "umidade_2m_pct",
    "UGRD10m": "vento_u_10m_ms",
    "VGRD10m": "vento_v_10m_ms",
    "APCPsfc": "chuva_acum_mm",
    "CAPEsfc": "cape_jkg",
    "PWATl200": "agua_precipitavel_mm",
    "LCDCl214": "nuvens_baixas_pct",
    "TCDCl200": "nuvens_totais_pct",
    "DSWRFsfc": "radiacao_solar_wm2",
}

VARIAVEIS_MONAN_ALVO: tuple[tuple[str, str], ...] = (
    ("t2m", "temp_2m_c"),
    ("q2", "umidade_especifica_2m_kgkg"),
    ("u10", "vento_u_10m_ms"),
    ("v10", "vento_v_10m_ms"),
    ("wind_speed_level1_max", "vento_max_nivel1_ms"),
    ("rainnc", "rainnc_acum_mm"),
    ("rainc", "rainc_acum_mm"),
    ("cape", "cape_jkg"),
    ("cin", "cin_jkg"),
    ("mlcape", "mlcape_jkg"),
    ("srh_0_3km", "srh_0_3km_m2s2"),
    ("rli", "lifted_index_k"),
    ("cldfrac_tot_UPP", "nuvens_totais_frac"),
    ("acswdnb", "radiacao_solar_acum_wm2"),
    ("mslp", "pressao_msl_hpa"),
    ("precipw", "agua_precipitavel_mm"),
)


@dataclass(frozen=True)
class SubChunkHdf5:
    """Fatia sub-chunk de linhas contíguas dentro de um chunk HDF5 não comprimido (`float32`)."""

    chunk_y_ini: int
    chunk_x_ini: int
    chunk_nx: int
    local_y0: int
    local_y1: int
    local_x0: int
    local_x1: int
    byte_inicio: int
    byte_fim_incl: int


@dataclass(frozen=True)
class MapaChunksMonan:
    """Layout HDF5 validado no passo `+00h` de uma rodada MONAN 10 km."""

    tamanho_arquivo: int
    lats: np.ndarray
    lons_180: np.ndarray
    chunks_por_var: dict[str, list[SubChunkHdf5]]


@dataclass(frozen=True)
class ConfiguracaoColetaCptec:
    """Parâmetros operacionais da coleta incremental dos modelos CPTEC/INPE."""

    cliente_r2: InterfaceClienteR2
    url_indice_picos: str = URL_INDICE_PICOS
    supabase_url: str | None = None
    supabase_secret_key: str | None = None
    url_wrf_pos: str = URL_CPTEC_WRF_7KM_POS
    url_monan_brutos: str = URL_CPTEC_MONAN_10KM
    dsn_sentry: str | None = None
    horizonte_wrf_horas: int = 168
    horizonte_monan_00z_horas: int = 168
    horizonte_monan_12z_horas: int = 120
    concorrencia_http: int = 6
    atraso_retry_s: float = 0.5
    agora: datetime | None = None


def _df_parquet_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd", compression_level=6)
    return buf.getvalue()


def deduplicar_celulas_grade_eixos(
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    lats_grade: np.ndarray,
    lons_grade_180: np.ndarray,
    prefixo_grade: str,
) -> tuple[list[CelulaProducao], list[CelulaProducao]]:
    """Deduplica pontos na grade definida por `(lats_grade, lons_grade_180)` isolando `publico` vs `calibracao`."""
    lat_min, lat_max = float(lats_grade.min()), float(lats_grade.max())
    lon_min, lon_max = float(lons_grade_180.min()), float(lons_grade_180.max())

    def _mapear(p: PontoProducao) -> tuple[int, int, float, float] | None:
        if not (lat_min - 0.15 <= p.latitude <= lat_max + 0.15 and lon_min - 0.15 <= p.longitude <= lon_max + 0.15):
            return None
        iy = int(np.argmin(np.abs(lats_grade - p.latitude)))
        ix = int(np.argmin(np.abs(lons_grade_180 - p.longitude)))
        return iy, ix, round(float(lats_grade[iy]), 4), round(float(lons_grade_180[ix]), 4)

    vistas_pub: dict[tuple[int, int], CelulaProducao] = {}
    for p in pontos_publicos:
        res = _mapear(p)
        if res is not None:
            iy, ix, lat_c, lon_c = res
            vistas_pub[(iy, ix)] = CelulaProducao(
                celula_id=f"{prefixo_grade}:{lat_c:.4f},{lon_c:.4f}",
                escopo="publico",
                idx_y=iy,
                idx_x=ix,
                latitude=lat_c,
                longitude=lon_c,
            )

    vistas_cal: dict[tuple[int, int], CelulaProducao] = {}
    for p in pontos_calibracao:
        res = _mapear(p)
        if res is not None:
            iy, ix, lat_c, lon_c = res
            if (iy, ix) in vistas_pub:
                continue
            vistas_cal[(iy, ix)] = CelulaProducao(
                celula_id=f"{prefixo_grade}:{lat_c:.4f},{lon_c:.4f}",
                escopo="calibracao",
                idx_y=iy,
                idx_x=ix,
                latitude=lat_c,
                longitude=lon_c,
            )

    return (
        sorted(vistas_pub.values(), key=lambda c: (c.idx_y, c.idx_x)),
        sorted(vistas_cal.values(), key=lambda c: (c.idx_y, c.idx_x)),
    )


def parsear_ctl_wrf(texto_ctl: str) -> dict[str, int]:
    """Extrai `{nome_var_ctl: idx_registro_inicial}` do bloco `vars ... ENDVARS` do GrADS `.ctl`."""
    em_vars = False
    idx_atual = 0
    mapa: dict[str, int] = {}
    achou_fim = False
    for linha in texto_ctl.splitlines():
        limpa = linha.strip()
        if not limpa or limpa.startswith("*"):
            continue
        low = limpa.lower()
        if low.startswith("vars "):
            em_vars = True
            continue
        if low == "endvars":
            achou_fim = True
            break
        if em_vars:
            partes = limpa.split()
            nome = partes[0]
            n_niveis_raw = int(partes[1].split(",")[0])
            mapa[nome] = idx_atual
            idx_atual += max(1, n_niveis_raw)
    if not achou_fim or not mapa:
        raise ValueError("Arquivo .ctl do CPTEC WRF inválido (bloco vars/ENDVARS ausente).")
    return mapa


def parsear_idx_wrf(conteudo_idx: bytes) -> np.ndarray:
    """Decodifica o `.idx` binário GrADS v3 do CPTEC WRF retornando offsets `(n_tempos, n_regs)`."""
    if len(conteudo_idx) < 24:
        raise ValueError("Arquivo .idx do CPTEC WRF truncado (cabeçalho < 24 bytes).")
    _, _, n_regs, n_tempos, _, _ = struct.unpack("<6i", conteudo_idx[:24])
    esperado = 24 + n_regs * n_tempos * 8
    if n_regs <= 0 or n_tempos <= 0 or len(conteudo_idx) != esperado:
        raise ValueError(
            f"Tamanho do .idx incompatível com o cabeçalho GrADS ({len(conteudo_idx)} != {esperado})."
        )
    bruto = np.frombuffer(conteudo_idx[24:], dtype="<i4").reshape(n_tempos, n_regs, 2)
    return bruto[:, :, 0].astype(np.int64)


def planejar_ranges_wrf_passo(
    offsets_passo: np.ndarray,
    indices_alvo: dict[str, int],
    margem_fusao_bytes: int = 131_072,
) -> list[tuple[int, int | None, list[tuple[str, int]]]]:
    """Planeja HTTP Ranges mínimos fundindo mensagens GRIB2 adjacentes das variáveis alvo."""
    ordenados = sorted({int(o) for o in offsets_passo if o >= 0})
    prox_offset = {ordenados[i]: ordenados[i + 1] for i in range(len(ordenados) - 1)}

    itens: list[tuple[int, int | None, str]] = []
    for nome_ctl, r_idx in indices_alvo.items():
        ini = int(offsets_passo[r_idx])
        prox = prox_offset.get(ini)
        fim = prox - 1 if prox is not None else None
        itens.append((ini, fim, nome_ctl))
    itens.sort(key=lambda x: x[0])

    grupos: list[tuple[int, int | None, list[tuple[str, int]]]] = []
    for ini, fim, nome_ctl in itens:
        if not grupos:
            grupos.append((ini, fim, [(nome_ctl, 0)]))
            continue
        g_ini, g_fim, g_itens = grupos[-1]
        if g_fim is not None and (ini - g_fim - 1) <= margem_fusao_bytes:
            g_itens.append((nome_ctl, ini - g_ini))
            grupos[-1] = (g_ini, fim, g_itens)
        else:
            grupos.append((ini, fim, [(nome_ctl, 0)]))
    return grupos


def _publicar_parquets_previsao_cptec(
    modelo_id: str,
    ref_dt: datetime,
    lead_horas: list[int],
    cels_pub: list[CelulaProducao],
    cels_cal: list[CelulaProducao],
    matrizes_por_col: dict[str, np.ndarray],
    cliente_r2: InterfaceClienteR2,
) -> list[str]:
    """Serializa e grava Parquets separados por escopo (`publico` vs `calibracao`) em `v2/.../cptec/`."""
    ref_s = int(ref_dt.timestamp())
    valid_s = np.array([ref_s + h * 3600 for h in lead_horas], dtype=np.int64)
    lead_arr = np.array(lead_horas, dtype=np.int16)
    n_t = len(lead_horas)
    carimbo = ref_dt.strftime("%Y%m%dT%H%M%SZ")
    particao = f"ano={ref_dt.year:04d}/mes={ref_dt.month:02d}/dia={ref_dt.day:02d}"
    chaves_pub: list[str] = []

    for escopo, ini_c, cels in (("publico", 0, cels_pub), ("calibracao", len(cels_pub), cels_cal)):
        if not cels:
            continue
        n_c = len(cels)
        total = n_c * n_t
        cols: dict[str, object] = {
            "reference_time_utc": pl.Series(np.full(total, ref_s * 1_000_000, dtype=np.int64)).cast(
                pl.Datetime("us", "UTC")
            ),
            "valid_time_utc": pl.Series(np.tile(valid_s * 1_000_000, n_c)).cast(pl.Datetime("us", "UTC")),
            "lead_hours": pl.Series(np.tile(lead_arr, n_c), dtype=pl.Int16),
            "celula_id": pl.Series(np.repeat([c.celula_id for c in cels], n_t), dtype=pl.String),
            "latitude": pl.Series(np.repeat([c.latitude for c in cels], n_t), dtype=pl.Float32),
            "longitude": pl.Series(np.repeat([c.longitude for c in cels], n_t), dtype=pl.Float32),
        }
        for nome_col, mat in matrizes_por_col.items():
            # mat tem shape (n_cels_total, n_t)
            fatia = mat[ini_c : ini_c + n_c, :]
            cols[nome_col] = pl.Series(np.ascontiguousarray(fatia).ravel(), dtype=pl.Float32)

        prefixo = "v2/previsoes/cptec" if escopo == "publico" else "v2/calibracao/previsoes/cptec"
        chave = f"{prefixo}/{particao}/{modelo_id}_{carimbo}.parquet"
        cliente_r2.publicar_objeto(chave, _df_parquet_bytes(pl.DataFrame(cols)), "application/vnd.apache.parquet")
        chaves_pub.append(chave)
    return chaves_pub


async def coletar_rodada_cptec_wrf_7km(
    dia: date,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    *,
    horizonte_horas: int = 168,
    url_base: str = URL_CPTEC_WRF_7KM_POS,
    concorrencia_http: int = 6,
    atraso_retry_s: float = 0.5,
) -> dict[str, object]:
    """Coleta a rodada `00Z` do CPTEC/INPE WRF 7 km via `.ctl` + `.idx` + HTTP `Range` (`206`)."""
    rodada_id = f"{dia.strftime('%Y%m%d')}00"
    pasta_url = f"{url_base.rstrip('/')}/{dia.year:04d}/{dia.month:02d}/{dia.day:02d}/00"
    url_ctl = f"{pasta_url}/WRF_cpt_07KM_{rodada_id}.ctl"
    url_idx = f"{pasta_url}/WRF_cpt_07KM_{rodada_id}.idx"

    async with httpx.AsyncClient(timeout=60.0) as cli:
        r_ctl = await requisitar_com_retry(cli, "GET", url_ctl, atraso_retry_s=atraso_retry_s)
        if r_ctl.status_code == 404:
            return {"modelo": "cptec_wrf_7km", "rodada": rodada_id, "status": "aguardando_rodada"}
        r_ctl.raise_for_status()
        r_idx = await requisitar_com_retry(cli, "GET", url_idx, atraso_retry_s=atraso_retry_s)
        if r_idx.status_code == 404:
            return {"modelo": "cptec_wrf_7km", "rodada": rodada_id, "status": "aguardando_rodada"}
        r_idx.raise_for_status()

        mapa_ctl = parsear_ctl_wrf(r_ctl.text)
        offsets = parsear_idx_wrf(r_idx.content)
        indices_alvo = {k: mapa_ctl[k] for k in VARIAVEIS_WRF_CTL_ALVO if k in mapa_ctl}
        n_passos = min(horizonte_horas + 1, int(offsets.shape[0]))
        ref_dt = datetime(dia.year, dia.month, dia.day, 0, 0, tzinfo=UTC)
        semaforo = asyncio.Semaphore(concorrencia_http)

        # Passo 0 também fornece a grade exata lat/lon para deduplicar células sem suposições
        async def _ler_passo(h: int) -> tuple[int, dict[str, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
            val_dt = ref_dt + timedelta(hours=h)
            url_grib = f"{pasta_url}/WRF_cpt_07KM_{rodada_id}_{val_dt.strftime('%Y%m%d%H')}.grib2"
            planos = planejar_ranges_wrf_passo(offsets[h], indices_alvo)
            grade_coords: tuple[np.ndarray, np.ndarray] | None = None
            decodificados: dict[str, np.ndarray] = {}

            async with semaforo:
                for ini, fim, itens in planos:
                    cab_range = f"bytes={ini}-{fim}" if fim is not None else f"bytes={ini}-"
                    resp = await requisitar_com_retry(
                        cli, "GET", url_grib, headers={"Range": cab_range}, atraso_retry_s=atraso_retry_s
                    )
                    resp.raise_for_status()
                    buf = resp.content
                    for nome_ctl, off_rel in itens:
                        meta = gribberish.parse_grib_message_metadata(buf, off_rel)
                        if grade_coords is None and h == 0:
                            lat_r, lon_r = meta.latlng()
                            lon_a = np.asarray(lon_r, dtype=np.float64)
                            lon_180 = np.where(lon_a > 180.0, lon_a - 360.0, lon_a)
                            grade_coords = (np.asarray(lat_r, dtype=np.float64), lon_180)
                        decodificados[nome_ctl] = gribberish.parse_grib_array(buf, off_rel).reshape(
                            meta.grid_shape
                        )
            return h, decodificados, grade_coords

        _, dec0, coords0 = await _ler_passo(0)
        lats_g, lons_g = coords0  # type: ignore[misc]
        cels_pub, cels_cal = deduplicar_celulas_grade_eixos(
            pontos_publicos, pontos_calibracao, lats_g, lons_g, "wrf7"
        )
        todas = [*cels_pub, *cels_cal]
        if not todas:
            return {"modelo": "cptec_wrf_7km", "rodada": rodada_id, "status": "sem_pontos"}

        ys = np.array([c.idx_y for c in todas], dtype=np.int32)
        xs = np.array([c.idx_x for c in todas], dtype=np.int32)

        matrizes: dict[str, np.ndarray] = {
            nome_ctl: np.full((len(todas), n_passos), np.nan, dtype=np.float32) for nome_ctl in indices_alvo
        }
        for nome_ctl, arr2d in dec0.items():
            matrizes[nome_ctl][:, 0] = arr2d[ys, xs].astype(np.float32)

        if n_passos > 1:
            restantes = await asyncio.gather(*(_ler_passo(h) for h in range(1, n_passos)))
            for h, dec_h, _ in restantes:
                for nome_ctl, arr2d in dec_h.items():
                    matrizes[nome_ctl][:, h] = arr2d[ys, xs].astype(np.float32)

    # Conversão física de unidades e diferenciação de APCP acumulado desde 00Z
    saida_cols: dict[str, np.ndarray] = {}
    for nome_ctl, nome_col in VARIAVEIS_WRF_CTL_ALVO.items():
        if nome_ctl not in matrizes:
            continue
        mat = matrizes[nome_ctl]
        if nome_ctl in ("TMP2m", "DPT2m"):
            saida_cols[nome_col] = mat - np.float32(273.15)
        elif nome_ctl in ("PRMSLmsl", "PRESsfc"):
            saida_cols[nome_col] = mat / np.float32(100.0)
        elif nome_ctl == "APCPsfc":
            inc = np.zeros_like(mat)
            if n_passos > 1:
                inc[:, 1:] = np.maximum(0.0, mat[:, 1:] - mat[:, :-1])
            saida_cols["chuva_mm"] = inc
        else:
            saida_cols[nome_col] = mat

    chaves = _publicar_parquets_previsao_cptec(
        "cptec_wrf_7km", ref_dt, list(range(n_passos)), cels_pub, cels_cal, saida_cols, cliente_r2
    )
    return {
        "modelo": "cptec_wrf_7km",
        "rodada": rodada_id,
        "status": "ok",
        "passos": n_passos,
        "chaves": chaves,
    }


class LeitorHttpRangePaginado(io.RawIOBase):
    """Arquivo somente-leitura via HTTP `Range` com cache de páginas para metadados HDF5."""

    def __init__(self, cliente: httpx.Client, url: str, tamanho_pagina: int = 65_536) -> None:
        self._cliente = cliente
        self._url = url
        head = cliente.head(url)
        head.raise_for_status()
        self.tamanho = int(head.headers["content-length"])
        self._pos = 0
        self._tam_pagina = tamanho_pagina
        self._cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        else:
            self._pos = self.tamanho + offset
        return self._pos

    def readinto(self, b: bytearray | memoryview) -> int:
        n = len(b)
        if self._pos >= self.tamanho or n == 0:
            return 0
        fim = min(self._pos + n, self.tamanho)
        saida = bytearray()
        cur = self._pos
        while cur < fim:
            pidx = cur // self._tam_pagina
            if pidx not in self._cache:
                p0 = pidx * self._tam_pagina
                p1 = min(p0 + self._tam_pagina - 1, self.tamanho - 1)
                r = self._cliente.get(self._url, headers={"Range": f"bytes={p0}-{p1}"})
                r.raise_for_status()
                self._cache[pidx] = r.content
            pag = self._cache[pidx]
            off = cur - pidx * self._tam_pagina
            pegar = min(len(pag) - off, fim - cur)
            saida.extend(pag[off : off + pegar])
            cur += pegar
        b[: len(saida)] = saida
        self._pos += len(saida)
        return len(saida)


def mapear_chunks_hdf5_monan_http(
    cliente_sync: httpx.Client,
    url_nc: str,
    variaveis: tuple[str, ...],
    y_min: int | None = None,
    y_max: int | None = None,
    x_min: int | None = None,
    x_max: int | None = None,
) -> MapaChunksMonan:
    """Inspeciona o layout HDF5 de um arquivo MONAN remoto e mapeia os sub-chunks da caixa alvo."""
    rf = LeitorHttpRangePaginado(cliente_sync, url_nc)
    with h5py.File(rf, "r") as f:
        lats = np.asarray(f["latitude"][:], dtype=np.float64)
        lons_raw = np.asarray(f["longitude"][:], dtype=np.float64)
        lons_180 = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)

        y0 = 0 if y_min is None else y_min
        y1 = len(lats) - 1 if y_max is None else y_max
        x0 = 0 if x_min is None else x_min
        x1 = len(lons_180) - 1 if x_max is None else x_max

        chunks_por_var: dict[str, list[SubChunkHdf5]] = {}
        for var in variaveis:
            ds = f[var]
            _, chy, chx = ds.chunks
            cy_ini, cy_fim = y0 // chy, y1 // chy
            cx_ini, cx_fim = x0 // chx, x1 // chx
            lista_sub: list[SubChunkHdf5] = []
            for cy in range(cy_ini, cy_fim + 1):
                for cx in range(cx_ini, cx_fim + 1):
                    orig_y, orig_x = cy * chy, cx * chx
                    info = ds.id.get_chunk_info_by_coord((0, orig_y, orig_x))
                    if info.filter_mask != 0 or ds.compression is not None:
                        raise ValueError(
                            f"Chunk HDF5 comprimido inesperado em MONAN '{var}' (esperado sem compressão)."
                        )
                    ly0 = max(0, y0 - orig_y)
                    ly1 = min(chy, y1 - orig_y + 1)
                    lx0 = max(0, x0 - orig_x)
                    lx1 = min(chx, x1 - orig_x + 1)
                    bytes_linha = chx * 4
                    b_ini = int(info.byte_offset) + ly0 * bytes_linha
                    b_fim = int(info.byte_offset) + ly1 * bytes_linha - 1
                    lista_sub.append(
                        SubChunkHdf5(orig_y, orig_x, chx, ly0, ly1, lx0, lx1, b_ini, b_fim)
                    )
            chunks_por_var[var] = lista_sub

    return MapaChunksMonan(rf.tamanho, lats, lons_180, chunks_por_var)


async def coletar_rodada_cptec_monan_10km(
    dia: date,
    hora_rodada: int,
    pontos_publicos: list[PontoProducao],
    pontos_calibracao: list[PontoProducao],
    cliente_r2: InterfaceClienteR2,
    *,
    horizonte_horas: int = 168,
    url_base: str = URL_CPTEC_MONAN_10KM,
    concorrencia_http: int = 6,
    atraso_retry_s: float = 0.5,
) -> dict[str, object]:
    """Coleta rodada `00Z` ou `12Z` do CPTEC/INPE MONAN 10 km via HTTP `Range` sub-chunk HDF5."""
    ref_dt = datetime(dia.year, dia.month, dia.day, hora_rodada, 0, tzinfo=UTC)
    rodada_id = ref_dt.strftime("%Y%m%d%H")
    pasta_url = f"{url_base.rstrip('/')}/{dia.year:04d}/{dia.month:02d}/{dia.day:02d}/{hora_rodada:02d}"
    leads = list(range(0, horizonte_horas + 1, 3))

    def _url_passo(h: int) -> str:
        val = ref_dt + timedelta(hours=h)
        return f"{pasta_url}/MONAN_DIAG_G_POS_GFS_{rodada_id}_{val.strftime('%Y%m%d%H')}.00.00.x5898242L55.nc"

    # Verifica disponibilidade de +00h e último passo antes de iniciar a coleta
    url_0 = _url_passo(0)
    url_ult = _url_passo(leads[-1])
    async with httpx.AsyncClient(timeout=60.0) as cli_chk:
        r0 = await requisitar_com_retry(cli_chk, "HEAD", url_0, atraso_retry_s=atraso_retry_s)
        if r0.status_code == 404:
            return {"modelo": "cptec_monan_10km", "rodada": rodada_id, "status": "aguardando_rodada"}
        r0.raise_for_status()
        ru = await requisitar_com_retry(cli_chk, "HEAD", url_ult, atraso_retry_s=atraso_retry_s)
        if ru.status_code == 404:
            return {"modelo": "cptec_monan_10km", "rodada": rodada_id, "status": "aguardando_rodada"}
        ru.raise_for_status()

    # Lê eixos e mapa de chunks 1 única vez no passo +00h
    vars_nc = tuple(v for v, _ in VARIAVEIS_MONAN_ALVO)
    with httpx.Client(timeout=60.0) as cli_sync:
        mapa_eixos = mapear_chunks_hdf5_monan_http(cli_sync, url_0, ())
        cels_pub, cels_cal = deduplicar_celulas_grade_eixos(
            pontos_publicos, pontos_calibracao, mapa_eixos.lats, mapa_eixos.lons_180, "monan10"
        )
        todas = [*cels_pub, *cels_cal]
        if not todas:
            return {"modelo": "cptec_monan_10km", "rodada": rodada_id, "status": "sem_pontos"}

        ys = np.array([c.idx_y for c in todas], dtype=np.int32)
        xs = np.array([c.idx_x for c in todas], dtype=np.int32)
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        mapa = mapear_chunks_hdf5_monan_http(cli_sync, url_0, vars_nc, y_min, y_max, x_min, x_max)

    ry = ys - y_min
    rx = xs - x_min
    ny_box = y_max - y_min + 1
    nx_box = x_max - x_min + 1
    n_t = len(leads)
    matrizes: dict[str, np.ndarray] = {
        var: np.full((len(todas), n_t), np.nan, dtype=np.float32) for var in vars_nc
    }
    semaforo = asyncio.Semaphore(concorrencia_http)

    async with httpx.AsyncClient(timeout=60.0) as cli:

        async def _ler_subchunk(url_nc: str, sc: SubChunkHdf5) -> np.ndarray:
            async with semaforo:
                resp = await requisitar_com_retry(
                    cli,
                    "GET",
                    url_nc,
                    headers={"Range": f"bytes={sc.byte_inicio}-{sc.byte_fim_incl}"},
                    atraso_retry_s=atraso_retry_s,
                )
                resp.raise_for_status()
            n_lin = sc.local_y1 - sc.local_y0
            return np.frombuffer(resp.content, dtype="<f4").reshape(n_lin, sc.chunk_nx)[
                :, sc.local_x0 : sc.local_x1
            ]

        for idx_t, h in enumerate(leads):
            url_nc = _url_passo(h)
            tarefas = [
                (var, sc, _ler_subchunk(url_nc, sc))
                for var in vars_nc
                for sc in mapa.chunks_por_var[var]
            ]
            blocos = await asyncio.gather(*(t[2] for t in tarefas))
            caixas = {var: np.full((ny_box, nx_box), np.nan, dtype=np.float32) for var in vars_nc}
            for (var, sc, _), sub_arr in zip(tarefas, blocos, strict=True):
                gy0 = sc.chunk_y_ini + sc.local_y0 - y_min
                gx0 = sc.chunk_x_ini + sc.local_x0 - x_min
                caixas[var][gy0 : gy0 + sub_arr.shape[0], gx0 : gx0 + sub_arr.shape[1]] = sub_arr
            for var in vars_nc:
                matrizes[var][:, idx_t] = caixas[var][ry, rx]

    # Conversão física e diferenciação de rainnc + rainc acumulados desde 00Z/12Z
    saida_cols: dict[str, np.ndarray] = {}
    for var_nc, col_dest in VARIAVEIS_MONAN_ALVO:
        mat = matrizes[var_nc]
        if var_nc == "t2m":
            saida_cols[col_dest] = mat - np.float32(273.15)
        elif var_nc == "mslp":
            saida_cols[col_dest] = mat / np.float32(100.0)
        elif var_nc in ("rainnc", "rainc"):
            inc = np.zeros_like(mat)
            if n_t > 1:
                inc[:, 1:] = np.maximum(0.0, mat[:, 1:] - mat[:, :-1])
            nome_inc = "chuva_estratiforme_mm" if var_nc == "rainnc" else "chuva_convectiva_mm"
            saida_cols[nome_inc] = inc
        else:
            saida_cols[col_dest] = mat
    saida_cols["chuva_mm"] = saida_cols["chuva_estratiforme_mm"] + saida_cols["chuva_convectiva_mm"]

    chaves = _publicar_parquets_previsao_cptec(
        "cptec_monan_10km", ref_dt, leads, cels_pub, cels_cal, saida_cols, cliente_r2
    )
    return {
        "modelo": "cptec_monan_10km",
        "rodada": rodada_id,
        "status": "ok",
        "passos": n_t,
        "chaves": chaves,
    }


async def executar_ciclo_cptec_modelos(cfg: ConfiguracaoColetaCptec) -> dict[str, object]:
    """Orquestra a coleta incremental diária do CPTEC WRF 7 km (`00Z`) e MONAN 10 km (`00Z`/`12Z`)."""
    agora = cfg.agora or datetime.now(tz=UTC)
    erros: list[dict[str, str]] = []
    pontos_pub = carregar_picos_publicos_http(cfg.url_indice_picos)
    pontos_cal = carregar_pontos_calibracao_supabase(cfg.supabase_url, cfg.supabase_secret_key)
    if not pontos_pub and not pontos_cal:
        return {"executado_em": agora.isoformat(), "status": "sem_pontos", "erros": erros}

    estado = ler_json_r2(cfg.cliente_r2, CHAVE_ESTADO_COLETA_CPTEC) or {
        "versao_schema": 1,
        "ultima_rodada_wrf_7km": "",
        "ultima_rodada_monan_10km": "",
    }
    resumo: dict[str, object] = {"executado_em": agora.isoformat(), "erros": erros}

    # 1. CPTEC WRF 7 km (rodada única 00Z, publicada ~07:00 UTC)
    dia_wrf = agora.date() if agora.hour >= 6 else (agora - timedelta(days=1)).date()
    id_wrf = f"{dia_wrf.strftime('%Y%m%d')}00"
    if id_wrf <= str(estado.get("ultima_rodada_wrf_7km", "")):
        resumo["wrf_7km"] = {"modelo": "cptec_wrf_7km", "rodada": id_wrf, "status": "ja_coletada"}
    else:
        try:
            r_wrf = await coletar_rodada_cptec_wrf_7km(
                dia_wrf,
                pontos_pub,
                pontos_cal,
                cfg.cliente_r2,
                horizonte_horas=cfg.horizonte_wrf_horas,
                url_base=cfg.url_wrf_pos,
                concorrencia_http=cfg.concorrencia_http,
                atraso_retry_s=cfg.atraso_retry_s,
            )
            resumo["wrf_7km"] = r_wrf
            if r_wrf["status"] == "ok":
                estado["ultima_rodada_wrf_7km"] = id_wrf
        except Exception as exc:
            erros.append({"contexto": "cptec_wrf_7km", "erro": f"{type(exc).__name__}: {exc}"})
            relatar_erro_sentry(cfg.dsn_sentry, SERVICO_SENTRY_CPTEC, "cptec_wrf_7km", exc)

    # 2. CPTEC MONAN 10 km (00Z 0..168h às ~06:25 UTC; 12Z 0..120h às ~17:55 UTC)
    if agora.hour >= 17:
        dia_mon, hora_mon, horiz_mon = agora.date(), 12, cfg.horizonte_monan_12z_horas
    elif agora.hour >= 6:
        dia_mon, hora_mon, horiz_mon = agora.date(), 0, cfg.horizonte_monan_00z_horas
    else:
        dia_mon, hora_mon, horiz_mon = (agora - timedelta(days=1)).date(), 12, cfg.horizonte_monan_12z_horas
    id_mon = f"{dia_mon.strftime('%Y%m%d')}{hora_mon:02d}"

    if id_mon <= str(estado.get("ultima_rodada_monan_10km", "")):
        resumo["monan_10km"] = {"modelo": "cptec_monan_10km", "rodada": id_mon, "status": "ja_coletada"}
    else:
        try:
            r_mon = await coletar_rodada_cptec_monan_10km(
                dia_mon,
                hora_mon,
                pontos_pub,
                pontos_cal,
                cfg.cliente_r2,
                horizonte_horas=horiz_mon,
                url_base=cfg.url_monan_brutos,
                concorrencia_http=cfg.concorrencia_http,
                atraso_retry_s=cfg.atraso_retry_s,
            )
            resumo["monan_10km"] = r_mon
            if r_mon["status"] == "ok":
                estado["ultima_rodada_monan_10km"] = id_mon
        except Exception as exc:
            erros.append({"contexto": "cptec_monan_10km", "erro": f"{type(exc).__name__}: {exc}"})
            relatar_erro_sentry(cfg.dsn_sentry, SERVICO_SENTRY_CPTEC, "cptec_monan_10km", exc)

    estado["atualizado_em"] = agora.isoformat()
    salvar_json_r2(cfg.cliente_r2, CHAVE_ESTADO_COLETA_CPTEC, estado)
    return resumo
