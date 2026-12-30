# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Guardião CI de integridade, contratos, invariantes físicos e higiene dos modelos ONNX em `modelos/`."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import onnx

from aresta_pipelines.consenso.pilares_canonicos import (
    COLUNAS_CHUVA_6H_107,
    COLUNAS_CHUVA_24H_86,
    COLUNAS_SECAGEM_86,
    IDX_COLUNAS_CHUVA_POR_PILAR,
    IDX_COLUNAS_SECAGEM_POR_PILAR,
)
from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import inferir_sessao_onnx_cpu
from aresta_pipelines.observacoes.fusao_areal_5fold import COLUNAS_FEATURES_FUSAO_V2
from aresta_pipelines.raios.features_raios_7d import COLUNAS_FEATURES_RAIOS_7D_V2, IDX_FONTES_RAIOS_V2

FamiliaInvariante = Literal["chuva_4cabecas", "secagem_4vars", "raios_3alvos"]
_IDX_TOA_SECAGEM = COLUNAS_SECAGEM_86.index("rad_toa_3h")

# Padrão que rejeita vazamento de caminhos locais de máquina em artefatos versionados no repositório público.
_PADRAO_CAMINHO_LOCAL = re.compile(
    r"([A-Za-z]:\\(?:Users|Renato)|/Users/|/home/|\\.gemini\\antigravity|\\scratch\\)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ContratoModeloVersionado:
    """Contrato esperado em CI para um artefato `.onnx` versionado em `modelos/`."""

    modelo_id: str
    n_features: int
    output_name: str
    n_saidas: int
    familia_invariante: FamiliaInvariante
    colunas_fonte_lider: tuple[int, ...]


CONTRATOS_MODELOS_VERSIONADOS: dict[str, ContratoModeloVersionado] = {
    "combinado_areal_v2_mlp_onnx": ContratoModeloVersionado(
        modelo_id="combinado_areal_v2_mlp_onnx",
        n_features=len(COLUNAS_FEATURES_FUSAO_V2),
        output_name="previsoes_4cabecas",
        n_saidas=4,
        familia_invariante="chuva_4cabecas",
        colunas_fonte_lider=(0, 1),
    ),
    "consenso_secagem_v1_mlp_onnx": ContratoModeloVersionado(
        modelo_id="consenso_secagem_v1_mlp_onnx",
        n_features=len(COLUNAS_SECAGEM_86),
        output_name="secagem_t_td_w_rad",
        n_saidas=4,
        familia_invariante="secagem_4vars",
        colunas_fonte_lider=tuple(IDX_COLUNAS_SECAGEM_POR_PILAR["wn3"]),
    ),
    "consenso_chuva_6h_v1_mlp_onnx": ContratoModeloVersionado(
        modelo_id="consenso_chuva_6h_v1_mlp_onnx",
        n_features=len(COLUNAS_CHUVA_6H_107),
        output_name="previsoes_4cabecas",
        n_saidas=4,
        familia_invariante="chuva_4cabecas",
        colunas_fonte_lider=tuple(IDX_COLUNAS_CHUVA_POR_PILAR["6h"]["wn3"]),
    ),
    "consenso_chuva_24h_v1_mlp_onnx": ContratoModeloVersionado(
        modelo_id="consenso_chuva_24h_v1_mlp_onnx",
        n_features=len(COLUNAS_CHUVA_24H_86),
        output_name="previsoes_4cabecas",
        n_saidas=4,
        familia_invariante="chuva_4cabecas",
        colunas_fonte_lider=tuple(IDX_COLUNAS_CHUVA_POR_PILAR["24h"]["wn3"]),
    ),
    "mlp_raios_multihead_7d_v2": ContratoModeloVersionado(
        modelo_id="mlp_raios_multihead_7d_v2",
        n_features=len(COLUNAS_FEATURES_RAIOS_7D_V2),
        output_name="probs_3alvos",
        n_saidas=3,
        familia_invariante="raios_3alvos",
        colunas_fonte_lider=tuple(IDX_FONTES_RAIOS_V2["wn3"]),
    ),
}


def auditar_invariantes_saida(
    familia: FamiliaInvariante,
    saida: np.ndarray,
    rad_toa_max: np.ndarray | None = None,
) -> list[str]:
    """Audita finitude e invariantes físicos obrigatórios de cada família de modelo ONNX."""
    y = np.asarray(saida, dtype=np.float32)
    if not np.all(np.isfinite(y)):
        return [f"{familia}: saída contém valores não finitos (NaN/Inf)."]

    eps = 1e-4
    erros: list[str] = []
    if familia == "chuva_4cabecas":
        chuva, p02, p2, p10 = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
        if np.any(chuva < -eps):
            erros.append(f"{familia}: chuva negativa detectada ({float(chuva.min()):.5f}).")
        if np.any((p02 < -eps) | (p02 > 1.0 + eps) | (p2 > p02 + eps) | (p10 > p2 + eps) | (p10 < -eps)):
            erros.append(f"{familia}: violação de monotonicidade probabilística (0 <= p10 <= p2 <= p02 <= 1).")
    elif familia == "secagem_4vars":
        temp, td, vento, rad = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
        if np.any(td > temp + eps):
            erros.append(f"{familia}: violação física Td > T ({float((td - temp).max()):.5f}).")
        if np.any(vento < -eps):
            erros.append(f"{familia}: vento negativo detectado ({float(vento.min()):.5f}).")
        if np.any(rad < -eps) or (rad_toa_max is not None and np.any(rad > rad_toa_max + 1e-2)):
            erros.append(f"{familia}: radiação solar fora do intervalo físico [0, TOA].")
    else:
        p25, p15, p10 = y[:, 0], y[:, 1], y[:, 2]
        if np.any((p25 < -eps) | (p25 > 1.0 + eps) | (p15 > p25 + eps) | (p10 > p25 + eps) | (p15 < -eps) | (p10 < -eps)):
            erros.append(f"{familia}: violação de inclusão probabilística (0 <= p15,p10 <= p25 <= 1).")
    return erros


def validar_higiene_arquivos_modelos(pasta_modelos: Path) -> list[str]:
    """Garante ausência de caminhos locais de máquina em todos os `.json` e `.md` sob `modelos/`."""
    erros: list[str] = []
    for arq in sorted(pasta_modelos.rglob("*")):
        if arq.is_file() and arq.suffix.lower() in {".json", ".md"}:
            texto = arq.read_text(encoding="utf-8")
            if _PADRAO_CAMINHO_LOCAL.search(texto):
                erros.append(f"{arq.relative_to(pasta_modelos).as_posix()}: contém caminho local de máquina proibido.")
    return erros


def _gerar_lote_sintetico_auditoria(contrato: ContratoModeloVersionado) -> np.ndarray:
    """Gera lote sintético determinístico (`8` linhas) para exercitar inferência CPU em CI."""
    rng = np.random.default_rng(2026)
    lote = rng.uniform(0.0, 5.0, size=(8, contrato.n_features)).astype(np.float32)
    if contrato.familia_invariante == "secagem_4vars":
        lote[:, _IDX_TOA_SECAGEM] = np.array([0.0, 0.0, 350.0, 600.0, 850.0, 500.0, 150.0, 0.0], dtype=np.float32)
    return lote


def _auditar_copia_markdown(raiz_repo: Path, rel_canonico: str, rel_copia: str) -> list[str]:
    arq_canonico = raiz_repo / rel_canonico
    arq_copia = raiz_repo / rel_copia
    if not arq_canonico.exists() or not arq_copia.exists():
        return [f"Documentação ausente para paridade: {rel_canonico} ↔ {rel_copia}"]
    if arq_canonico.read_text(encoding="utf-8") != arq_copia.read_text(encoding="utf-8"):
        return [f"Cópia documental divergente da fonte canônica: {rel_copia} != {rel_canonico}"]
    return []


def _auditar_entrada_modelo(raiz_repo: Path, entrada: dict[str, object], guia_canonico: str) -> list[str]:
    modelo_id = str(entrada["id"])
    contrato = CONTRATOS_MODELOS_VERSIONADOS[modelo_id]
    arq_onnx = raiz_repo / str(entrada["caminho_onnx"])
    erros: list[str] = []

    if not (raiz_repo / str(entrada["manifesto"])).exists():
        erros.append(f"{modelo_id}: manifesto ausente ({entrada['manifesto']}).")
    erros.extend(
        _auditar_copia_markdown(raiz_repo, str(entrada["ficha_tecnica_canonica"]), str(entrada["ficha_tecnica_copia"]))
    )
    erros.extend(_auditar_copia_markdown(raiz_repo, guia_canonico, str(entrada["guia_arquitetura_copia"])))

    if not arq_onnx.exists():
        return [*erros, f"{modelo_id}: arquivo ONNX ausente ({entrada['caminho_onnx']})."]

    conteudo = arq_onnx.read_bytes()
    if len(conteudo) != int(entrada["tamanho_bytes"]):
        erros.append(f"{modelo_id}: tamanho divergente ({len(conteudo)} vs {entrada['tamanho_bytes']}).")
    sha_atual = hashlib.sha256(conteudo).hexdigest()
    if sha_atual != str(entrada["sha256"]):
        erros.append(f"{modelo_id}: SHA-256 divergente do catálogo ({sha_atual[:12]}).")

    modelo = onnx.load(str(arq_onnx))
    onnx.checker.check_model(modelo)
    opset = int(modelo.opset_import[0].version)
    inp = modelo.graph.input[0]
    out = modelo.graph.output[0]
    d_in = int(inp.type.tensor_type.shape.dim[1].dim_value)
    d_out = int(out.type.tensor_type.shape.dim[1].dim_value)
    tem_isnan = any(n.op_type == "IsNaN" for n in modelo.graph.node)

    if (
        opset != 17
        or not tem_isnan
        or inp.name != "features"
        or d_in != contrato.n_features
        or out.name != contrato.output_name
        or d_out != contrato.n_saidas
    ):
        erros.append(
            f"{modelo_id}: contrato de tensor/opset inválido (opset={opset}, IsNaN={tem_isnan}, "
            f"{inp.name}[{d_in}] -> {out.name}[{d_out}])."
        )
        return erros

    lote_normal = _gerar_lote_sintetico_auditoria(contrato)
    lote_sem_lider = lote_normal.copy()
    lote_sem_lider[:, list(contrato.colunas_fonte_lider)] = np.nan
    lote_tudo_nan = np.full_like(lote_normal, np.nan)
    toa_normal = lote_normal[:, _IDX_TOA_SECAGEM] if contrato.familia_invariante == "secagem_4vars" else None

    for nome_regime, lote, toa in (
        ("normal", lote_normal, toa_normal),
        ("sem_fonte_lider", lote_sem_lider, toa_normal),
        ("100pct_nan", lote_tudo_nan, None),
    ):
        pred = inferir_sessao_onnx_cpu(arq_onnx, lote, tamanho_lote=4)
        for err in auditar_invariantes_saida(contrato.familia_invariante, pred, toa):
            erros.append(f"{modelo_id}[{nome_regime}]: {err}")
    return erros


def validar_modelos_onnx_repositorio(raiz_repo: Path) -> list[str]:
    """Audita o catálogo, integridade SHA-256, inferência CPU, invariantes e higiene de `modelos/`."""
    pasta_modelos = raiz_repo / "modelos"
    arq_catalogo = pasta_modelos / "catalogo_modelos.json"
    if not arq_catalogo.exists():
        return [f"Catálogo de modelos ausente: {arq_catalogo}"]

    catalogo = json.loads(arq_catalogo.read_text(encoding="utf-8"))
    guia_canonico = str(catalogo["guia_arquitetura"])
    entradas = catalogo["modelos"]
    ids_presentes = {str(item["id"]) for item in entradas}

    erros: list[str] = []
    faltantes = sorted(set(CONTRATOS_MODELOS_VERSIONADOS) - ids_presentes)
    if faltantes:
        erros.append(f"Modelos obrigatórios ausentes no catálogo: {faltantes}")

    for entrada in entradas:
        modelo_id = str(entrada["id"])
        if modelo_id not in CONTRATOS_MODELOS_VERSIONADOS:
            erros.append(f"Modelo desconhecido sem contrato em CI: {modelo_id}")
            continue
        erros.extend(_auditar_entrada_modelo(raiz_repo, entrada, guia_canonico))

    erros.extend(validar_higiene_arquivos_modelos(pasta_modelos))
    return erros
