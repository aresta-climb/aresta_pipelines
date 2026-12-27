# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Coletor e conversor do histórico horário do INMET (`2026.zip`) para Parquet (`zstd`)."""

from __future__ import annotations

import zipfile
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from aresta_pipelines.configuracao import (
    DATA_FIM_RECORTE_A,
    DATA_INICIO_RECORTE_A,
    DIR_PARQUET_OBSERVACOES,
)
from aresta_pipelines.malha.cadastro_inmet import garantir_zip_inmet


def _parsear_num(texto: str) -> float | None:
    limpo = texto.strip().replace(",", ".")
    if not limpo:
        return None
    try:
        val = float(limpo)
    except ValueError:
        return None
    if val <= -9000.0:
        return None
    return val


def _parsear_timestamp_inmet(data_str: str, hora_str: str) -> datetime | None:
    d = data_str.strip().replace("-", "/")
    h = hora_str.strip().replace(" UTC", "").replace(":", "")
    if len(d) != 10 or len(h) < 4:
        return None
    try:
        return datetime(
            int(d[0:4]),
            int(d[5:7]),
            int(d[8:10]),
            int(h[0:2]),
            int(h[2:4]),
            tzinfo=UTC,
        )
    except ValueError:
        return None


def ingerir_inmet_recorte(
    data_inicio: date = DATA_INICIO_RECORTE_A,
    data_fim: date = DATA_FIM_RECORTE_A,
    caminho_zip: Path | None = None,
    dir_saida: Path | None = None,
    sobrescrever: bool = False,
) -> dict[str, object]:
    """Extrai dados horários do INMET de `2026.zip` no intervalo informado para Parquet (`zstd`).

    Particiona por `ano=AAAA/mes=MM/dados.parquet` (ou único arquivo quando `data_inicio == data_fim`).
    """
    arq_zip = garantir_zip_inmet(caminho_zip)
    base_saida = dir_saida or (DIR_PARQUET_OBSERVACOES / "inmet")
    base_saida.mkdir(parents=True, exist_ok=True)

    prefixo_inicio = data_inicio.strftime("%Y/%m/%d")
    prefixo_fim = data_fim.strftime("%Y/%m/%d")

    meses_esperados = sorted({(d.year, d.month) for d in _iterar_meses(data_inicio, data_fim)})
    meses_pendentes = set()
    for ano, mes in meses_esperados:
        alvo = base_saida / f"ano={ano:04d}" / f"mes={mes:02d}" / "dados.parquet"
        if sobrescrever or not alvo.exists():
            meses_pendentes.add((ano, mes))

    if not meses_pendentes:
        return {
            "fonte": "inmet",
            "status": "ja_existente",
            "meses_gravados": [],
            "total_linhas": 0,
        }

    buffers_por_mes: dict[tuple[int, int], list[tuple]] = defaultdict(list)
    estacoes_lidas = 0
    ultima_data_encontrada: str | None = None

    with zipfile.ZipFile(arq_zip, "r") as zf:
        nomes_csv = sorted(n for n in zf.namelist() if n.upper().endswith(".CSV"))
        for nome_csv in nomes_csv:
            with zf.open(nome_csv, "r") as f:
                meta: dict[str, str] = {}
                for _ in range(8):
                    linha = f.readline().decode("latin-1", errors="replace").strip()
                    if ";" in linha:
                        chave, valor = linha.split(";", 1)
                        meta[chave.strip().upper()] = valor.strip()
                f.readline()  # cabeçalho

                codigo = meta.get("CODIGO (WMO):", "").strip().upper()
                uf = meta.get("UF:", "").strip().upper()
                if not codigo:
                    continue
                estacoes_lidas += 1
                ponto_id = f"inmet:{codigo}"

                for raw in f:
                    linha = raw.decode("latin-1", errors="replace")
                    if len(linha) < 15:
                        continue
                    data_str = linha[:10].replace("-", "/")
                    if data_str < prefixo_inicio or data_str > prefixo_fim:
                        continue
                    ano = int(data_str[0:4])
                    mes = int(data_str[5:7])
                    if (ano, mes) not in meses_pendentes:
                        continue

                    partes = linha.rstrip("\r\n").split(";")
                    if len(partes) < 19:
                        continue
                    ts = _parsear_timestamp_inmet(partes[0], partes[1])
                    if ts is None:
                        continue

                    chuva = _parsear_num(partes[2])
                    if chuva is not None and chuva < 0:
                        chuva = None
                    pressao = _parsear_num(partes[3])
                    rad_kjm2 = _parsear_num(partes[6])
                    if rad_kjm2 is not None and rad_kjm2 < 0:
                        rad_kjm2 = None
                    rad_wm2 = (rad_kjm2 / 3.6) if rad_kjm2 is not None else None
                    temp_c = _parsear_num(partes[7])
                    orvalho_c = _parsear_num(partes[8])
                    ur_pct = _parsear_num(partes[15])
                    if ur_pct is not None and not (0.0 <= ur_pct <= 100.0):
                        ur_pct = None
                    vento_dir = _parsear_num(partes[16])
                    vento_raj = _parsear_num(partes[17])
                    vento_vel = _parsear_num(partes[18])

                    # Ignora linhas totalmente nulas para manter o Parquet enxuto
                    if (
                        chuva is None
                        and temp_c is None
                        and orvalho_c is None
                        and ur_pct is None
                        and vento_vel is None
                        and rad_wm2 is None
                    ):
                        continue

                    if ultima_data_encontrada is None or data_str > ultima_data_encontrada:
                        ultima_data_encontrada = data_str

                    buffers_por_mes[(ano, mes)].append(
                        (
                            ts,
                            ponto_id,
                            codigo,
                            uf,
                            chuva,
                            temp_c,
                            orvalho_c,
                            ur_pct,
                            vento_vel,
                            vento_raj,
                            vento_dir,
                            rad_wm2,
                            pressao,
                        )
                    )

    schema = {
        "timestamp_utc": pl.Datetime("us", "UTC"),
        "ponto_id": pl.String,
        "codigo_inmet": pl.String,
        "uf": pl.String,
        "chuva_mm": pl.Float32,
        "temp_c": pl.Float32,
        "ponto_orvalho_c": pl.Float32,
        "umidade_rel_pct": pl.Float32,
        "vento_vel_ms": pl.Float32,
        "vento_rajada_ms": pl.Float32,
        "vento_dir_graus": pl.Float32,
        "radiacao_global_wm2": pl.Float32,
        "pressao_estacao_hpa": pl.Float32,
    }

    meses_gravados: list[str] = []
    total_linhas = 0
    total_bytes = 0

    for (ano, mes) in sorted(meses_pendentes):
        linhas = buffers_por_mes.get((ano, mes), [])
        if not linhas:
            continue
        df = pl.DataFrame(linhas, schema=schema, orient="row").sort(["ponto_id", "timestamp_utc"])
        pasta = base_saida / f"ano={ano:04d}" / f"mes={mes:02d}"
        pasta.mkdir(parents=True, exist_ok=True)
        destino = pasta / "dados.parquet"
        temp = pasta / "dados.parquet.tmp"
        df.write_parquet(temp, compression="zstd", compression_level=5)
        temp.replace(destino)
        meses_gravados.append(f"{ano:04d}-{mes:02d}")
        total_linhas += df.height
        total_bytes += destino.stat().st_size

    return {
        "fonte": "inmet",
        "status": "ok",
        "estacoes_varridas": estacoes_lidas,
        "meses_gravados": meses_gravados,
        "ultima_data_disponivel_no_zip": ultima_data_encontrada,
        "total_linhas": total_linhas,
        "tamanho_bytes": total_bytes,
    }


def _iterar_meses(inicio: date, fim: date) -> list[date]:
    atual = date(inicio.year, inicio.month, 1)
    limite = date(fim.year, fim.month, 1)
    saida: list[date] = []
    while atual <= limite:
        saida.append(atual)
        if atual.month == 12:
            atual = date(atual.year + 1, 1, 1)
        else:
            atual = date(atual.year, atual.month + 1, 1)
    return saida
