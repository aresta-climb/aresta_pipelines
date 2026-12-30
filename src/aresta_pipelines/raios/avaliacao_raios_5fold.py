# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Validação espacial 5-Fold (`0,5°`), auditoria por faixas de UX e empacotamento do modelo ONNX."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from aresta_pipelines.raios.classificador_ux_raios import (
    LIMIAR_ALTO,
    LIMIAR_ATENCAO,
    LIMIAR_BAIXO,
)
from aresta_pipelines.raios.modelo_mlp_onnx import (
    PesosMlpRaiosMultiHead,
    exportar_mlp_raios_para_onnx,
    forward_mlp_numpy,
    inferir_mlp_raios_onnx,
)

VERSAO_MODELO_RAIOS_V1 = "mlp_raios_multihead_7d_v1"
FICHA_TECNICA_RAIOS_PADRAO = Path(__file__).resolve().parent / f"{VERSAO_MODELO_RAIOS_V1}.md"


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


def exportar_pacote_modelo_raios_v1(
    *,
    pesos: PesosMlpRaiosMultiHead,
    nomes_features: tuple[str, ...],
    X_auditoria: np.ndarray,
    metricas_5fold: dict[str, object],
    dir_saida: Path,
    caminho_ficha_origem: Path | None = None,
) -> dict[str, object]:
    """Exporta `.onnx`, audita paridade NumPy vs `onnxruntime`, grava JSONs e copia `FICHA_TECNICA.md`."""
    if len(nomes_features) != int(pesos.log_mask.shape[0]):
        raise ValueError(
            f"Número de nomes de features ({len(nomes_features)}) difere dos pesos ({pesos.log_mask.shape[0]})."
        )

    dir_saida.mkdir(parents=True, exist_ok=True)
    arq_onnx = dir_saida / f"{VERSAO_MODELO_RAIOS_V1}.onnx"
    exportar_mlp_raios_para_onnx(pesos, arq_onnx)

    _, probs_np = forward_mlp_numpy(X_auditoria, pesos)
    probs_ort = inferir_mlp_raios_onnx(arq_onnx, X_auditoria)
    erro_max = float(np.max(np.abs(probs_np - probs_ort))) if len(X_auditoria) else 0.0

    sha256 = hashlib.sha256(arq_onnx.read_bytes()).hexdigest()
    manifesto: dict[str, object] = {
        "versao": VERSAO_MODELO_RAIOS_V1,
        "gerado_em_utc": datetime.now(tz=UTC).isoformat(),
        "arquivo_onnx": arq_onnx.name,
        "tamanho_bytes": arq_onnx.stat().st_size,
        "sha256_onnx": sha256,
        "n_features": len(nomes_features),
        "features": list(nomes_features),
        "alvos": ["prob_raio_25km_n2", "prob_raio_15km_n2", "prob_tempestade_forte_25km_n10"],
        "temperaturas_calibracao": [round(float(t), 5) for t in pesos.temperaturas],
        "erro_max_paridade_onnx": erro_max,
    }
    (dir_saida / "manifesto.json").write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (dir_saida / "metricas_5fold.json").write_text(
        json.dumps(metricas_5fold, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ficha_src = caminho_ficha_origem or FICHA_TECNICA_RAIOS_PADRAO
    if ficha_src.exists():
        shutil.copy2(ficha_src, dir_saida / "FICHA_TECNICA.md")
    return manifesto
