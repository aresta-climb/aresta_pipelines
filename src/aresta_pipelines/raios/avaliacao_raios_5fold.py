# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Validação 5-Fold, auditoria de invariantes físicos, faixas de UX e empacotamento de raios v2."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import auditar_artefato_onnx, inferir_sessao_onnx_cpu
from aresta_pipelines.raios.classificador_ux_raios import (
    LIMIAR_ALTO,
    LIMIAR_ATENCAO,
    LIMIAR_BAIXO,
)
from aresta_pipelines.raios.features_raios_7d import COLUNAS_FEATURES_RAIOS_7D_V2
from aresta_pipelines.raios.modelo_mlp_onnx import (
    PesosMlpRaiosMultiHeadV2,
    exportar_mlp_raios_v2_para_onnx,
    forward_mlp_raios_v2_numpy,
)

VERSAO_MODELO_RAIOS_V2 = "mlp_raios_multihead_7d_v2"
PASTA_RAIOS = Path(__file__).resolve().parent
FICHA_TECNICA_RAIOS_PADRAO = PASTA_RAIOS / f"{VERSAO_MODELO_RAIOS_V2}.md"
GUIA_ARQUITETURA_ONNX = PASTA_RAIOS.parent / "modelos_onnx" / "arquitetura_mlp_multihead_onnx.md"


def atribuir_folds_espaciais(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    n_folds: int = 5,
    passo_graus: float = 0.5,
) -> np.ndarray:
    """Agrupa pontos em blocos espaciais `passo_graus × passo_graus` e atribui `GroupKFold`."""
    lats = np.asarray(latitudes, dtype=np.float64)
    lons = np.asarray(longitudes, dtype=np.float64)
    iy = np.floor(lats / passo_graus).astype(np.int64)
    ix = np.floor(lons / passo_graus).astype(np.int64)
    grupos = iy * 100_000 + ix
    folds = np.zeros(len(lats), dtype=np.int32)
    gkf = GroupKFold(n_splits=n_folds)
    for k, (_, idx_val) in enumerate(gkf.split(lats, groups=grupos)):
        folds[idx_val] = k
    return folds


def auditar_violacoes_inclusao_raios(probs_3alvos: np.ndarray, tol: float = 1e-6) -> dict[str, int]:
    """Audita os invariantes físicos de inclusão de conjuntos (`p15 <= p25` e `p10 <= p25`)."""
    p = np.asarray(probs_3alvos, dtype=np.float64)
    v15 = p[:, 1] > (p[:, 0] + tol)
    v10 = p[:, 2] > (p[:, 0] + tol)
    return {
        "p15_maior_p25": int(v15.sum()),
        "p10_maior_p25": int(v10.sum()),
        "total_violacoes": int((v15 | v10).sum()),
    }


def calcular_metricas_probabilisticas(
    y_true: np.ndarray,
    prob: np.ndarray,
    *,
    n_bins_ece: int = 10,
) -> dict[str, float]:
    """Calcula `AUC-ROC`, `PR-AUC`, `Brier`, `BSS`, `ECE`, `CSI*`, `POD*` e `FAR*`."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    taxa_base = float(y.mean())
    if taxa_base <= 0.0 or taxa_base >= 1.0:
        return {
            "n": float(len(y)),
            "taxa_base": taxa_base,
            "auc_roc": float("nan"),
            "pr_auc": float("nan"),
            "brier": float(brier_score_loss(y, p)),
            "bss": float("nan"),
            "ece": float("nan"),
            "csi_otimo": float("nan"),
            "pod_otimo": float("nan"),
            "far_otimo": float("nan"),
        }

    brier = float(brier_score_loss(y, p))
    brier_ref = taxa_base * (1.0 - taxa_base)
    bss = 1.0 - (brier / brier_ref)

    bordas = np.linspace(0.0, 1.0, n_bins_ece + 1)
    ece = 0.0
    for i in range(n_bins_ece):
        m = (p >= bordas[i]) & (p < bordas[i + 1] if i < n_bins_ece - 1 else p <= bordas[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / len(y)) * abs(float(p[m].mean()) - float(y[m].mean()))

    melhor_csi, melhor_pod, melhor_far = 0.0, 0.0, 1.0
    for thr in np.linspace(0.05, 0.90, 35):
        pred = p >= thr
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum((~pred) & (y == 1)))
        csi = tp / max(1, tp + fp + fn)
        if csi > melhor_csi:
            melhor_csi = csi
            melhor_pod = tp / max(1, tp + fn)
            melhor_far = fp / max(1, tp + fp)

    return {
        "n": float(len(y)),
        "taxa_base": round(taxa_base, 5),
        "auc_roc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(brier, 5),
        "bss": round(float(bss), 4),
        "ece": round(float(ece), 5),
        "csi_otimo": round(float(melhor_csi), 4),
        "pod_otimo": round(float(melhor_pod), 4),
        "far_otimo": round(float(melhor_far), 4),
    }


def resumir_faixas_ux_observadas(
    prob_25km: np.ndarray,
    y_25km: np.ndarray,
    y_15km: np.ndarray,
    y_forte_n10: np.ndarray,
) -> list[dict[str, object]]:
    """Calcula frequências empíricas reais para os 4 níveis calibrados de UX (`<15%`, `15–40%`, `40–70%`, `>=70%`)."""
    p = np.asarray(prob_25km, dtype=np.float64)
    y25 = np.asarray(y_25km, dtype=np.float64)
    y15 = np.asarray(y_15km, dtype=np.float64)
    y10 = np.asarray(y_forte_n10, dtype=np.float64)
    n_tot = max(1, len(p))

    faixas = (
        ("baixo", 0.0, LIMIAR_BAIXO, False),
        ("atencao", LIMIAR_BAIXO, LIMIAR_ATENCAO, False),
        ("alto", LIMIAR_ATENCAO, LIMIAR_ALTO, False),
        ("muito_alto", LIMIAR_ALTO, 1.0, True),
    )
    saida: list[dict[str, object]] = []
    for nome, lo, hi, incluir_topo in faixas:
        m = (p >= lo) & (p <= hi if incluir_topo else p < hi)
        n = int(m.sum())
        saida.append(
            {
                "nivel": nome,
                "n": n,
                "pct_amostras": round(n / n_tot, 4),
                "prob_media_prevista": round(float(p[m].mean()), 4) if n else None,
                "taxa_real_25km": round(float(y25[m].mean()), 4) if n else None,
                "taxa_real_15km": round(float(y15[m].mean()), 4) if n else None,
                "taxa_real_forte_n10": round(float(y10[m].mean()), 4) if n else None,
            }
        )
    return saida


def exportar_pacote_modelo_raios_v2(
    *,
    pesos: PesosMlpRaiosMultiHeadV2,
    nomes_features: tuple[str, ...],
    X_auditoria: np.ndarray,
    metricas_5fold: dict[str, object],
    dir_saida: Path,
    caminho_ficha_origem: Path | None = None,
) -> dict[str, object]:
    """Exporta `.onnx` v2, audita paridade/invariantes, grava JSONs e copia Fichas Técnicas."""
    if len(nomes_features) != len(COLUNAS_FEATURES_RAIOS_7D_V2):
        raise ValueError(
            f"Número de nomes de features ({len(nomes_features)}) difere do contrato v2 ({len(COLUNAS_FEATURES_RAIOS_7D_V2)})."
        )

    dir_saida.mkdir(parents=True, exist_ok=True)
    arq_onnx = dir_saida / f"{VERSAO_MODELO_RAIOS_V2}.onnx"
    exportar_mlp_raios_v2_para_onnx(pesos, arq_onnx)

    probs_ref = forward_mlp_raios_v2_numpy(X_auditoria, pesos)
    audit = auditar_artefato_onnx(arq_onnx, X_auditoria, probs_ref)
    probs_ort = inferir_sessao_onnx_cpu(arq_onnx, X_auditoria)
    violacoes = auditar_violacoes_inclusao_raios(probs_ort)

    sha256 = hashlib.sha256(arq_onnx.read_bytes()).hexdigest()
    manifesto: dict[str, object] = {
        "versao": VERSAO_MODELO_RAIOS_V2,
        "gerado_em_utc": datetime.now(tz=UTC).isoformat(),
        "arquivo_onnx": arq_onnx.name,
        "tamanho_bytes": audit.tamanho_bytes,
        "sha256_onnx": sha256,
        "n_features": len(nomes_features),
        "features": list(nomes_features),
        "alvos": ["prob_raio_25km_n2", "prob_raio_15km_n2", "prob_tempestade_forte_25km_n10"],
        "temperaturas_com_wn3": [round(float(t), 5) for t in pesos.temp_com_wn3],
        "temperaturas_sem_wn3": [round(float(t), 5) for t in pesos.temp_sem_wn3],
        "erro_max_paridade_onnx": audit.erro_max_paridade,
        "violacoes_fisicas_auditoria": violacoes["total_violacoes"],
    }

    for nome_arq, payload in (("manifesto.json", manifesto), ("metricas_5fold.json", metricas_5fold)):
        destino = dir_saida / nome_arq
        tmp = dir_saida / f"{nome_arq}.tmp"
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, destino)

    ficha_src = caminho_ficha_origem or FICHA_TECNICA_RAIOS_PADRAO
    shutil.copy2(ficha_src, dir_saida / "FICHA_TECNICA.md")
    shutil.copy2(GUIA_ARQUITETURA_ONNX, dir_saida / GUIA_ARQUITETURA_ONNX.name)
    return manifesto
