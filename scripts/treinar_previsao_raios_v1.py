# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Treina, calibra (Temperature Scaling OOF) e exporta `mlp_raios_multihead_7d_v1.onnx` (Fase 3).

Executa validação cruzada espacial estrita 5-Fold (`0,5° × 0,5°`) sobre o dataset unificado de
`6–168 h` alinhado em BRT (`573` pontos públicos = `32` picos + `541` INMET, zero registros
privados), utilizando aceleração GPU (`torch` CUDA) quando disponível na máquina de treino e
repassando as matrizes puras (`PesosMlpRaiosMultiHead`) ao exportador ONNX opset 17 independente
de framework (`aresta_pipelines.raios.modelo_mlp_onnx`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from aresta_pipelines.configuracao import DIR_DADOS
from aresta_pipelines.producao.r2_sigv4 import executar_com_guarda_sentry
from aresta_pipelines.raios.avaliacao_raios_5fold import (
    atribuir_folds_espaciais,
    calcular_metricas_probabilisticas,
    exportar_pacote_modelo_raios_v1,
    resumir_faixas_ux_observadas,
)
from aresta_pipelines.raios.features_raios_7d import (
    COLUNAS_FEATURES_RAIOS_7D,
    enriquecer_features_raios_7d,
    extrair_matriz_features_raios_7d,
    mascara_log1p_features_raios_7d,
)
from aresta_pipelines.raios.modelo_mlp_onnx import (
    BlocoResidualPesos,
    PesosMlpRaiosMultiHead,
    ajustar_preprocessamento,
    ajustar_temperatura_logits,
    treinar_mlp_multihead_numpy,
)

SERVICO_SENTRY_RAIOS = "aresta-pipelines-treinar-raios-v1"
DATASET_PADRAO = DIR_DADOS / "parquet" / "raios_treino_6h_7d.parquet"
DIR_MODELO_PADRAO = DIR_DADOS / "modelos" / "previsao_raios_v1"


def _treinar_fold_torch_cuda(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    X_val: np.ndarray,
    log_mask: np.ndarray,
    *,
    dim_oculta: int,
    epocas: int,
    batch_size: int,
    semente: int,
) -> tuple[PesosMlpRaiosMultiHead, np.ndarray]:
    """Treina um fold na GPU via PyTorch mantendo paridade exata com `PesosMlpRaiosMultiHead`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(semente)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = np.random.default_rng(semente)
    sub = X_tr if len(X_tr) <= 800_000 else X_tr[rng.choice(len(X_tr), size=800_000, replace=False)]
    med, media, desvio = ajustar_preprocessamento(sub, log_mask)

    class _Bloco(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d, d)
            self.ln1 = nn.LayerNorm(d)
            self.fc2 = nn.Linear(d, d)
            self.ln2 = nn.LayerNorm(d)
            self.drop = nn.Dropout(0.10)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.drop(F.silu(self.ln1(self.fc1(x))))
            h = self.drop(self.ln2(self.fc2(h)))
            return F.silu(x + h)

    class _Rede(nn.Module):
        def __init__(self, d_in: int, h_dim: int) -> None:
            super().__init__()
            self.register_buffer("lm", torch.from_numpy(log_mask))
            self.register_buffer("med", torch.from_numpy(med))
            self.register_buffer("mu", torch.from_numpy(media))
            self.register_buffer("sd", torch.from_numpy(desvio))
            self.in_fc = nn.Linear(d_in * 2, h_dim)
            self.in_ln = nn.LayerNorm(h_dim)
            self.b1 = _Bloco(h_dim)
            self.b2 = _Bloco(h_dim)
            self.head = nn.Linear(h_dim, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            is_nan = torch.isnan(x)
            xc = torch.where(is_nan, self.med, x)
            xl = torch.log1p(torch.clamp(xc, min=0.0))
            xt = torch.where(self.lm > 0.5, xl, xc)
            xn = torch.clamp((xt - self.mu) / self.sd, -10.0, 10.0)
            h = F.silu(self.in_ln(self.in_fc(torch.cat([xn, is_nan.to(x.dtype)], dim=1))))
            h = self.b2(self.b1(h))
            return self.head(h)

    rede = _Rede(X_tr.shape[1], dim_oculta).to(device)
    opt = torch.optim.AdamW(rede.parameters(), lr=2.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epocas, eta_min=5e-5)

    melhor_loss = float("inf")
    melhor_estado = None
    n_tr = len(X_tr)

    for _ in range(epocas):
        rede.train()
        perm = rng.permutation(n_tr)
        for ini in range(0, n_tr, batch_size):
            sl = perm[ini : ini + batch_size]
            xb = torch.from_numpy(X_tr[sl]).to(device, non_blocking=True)
            yb = torch.from_numpy(y_tr[sl]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(rede(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rede.parameters(), 2.0)
            opt.step()
        sched.step()

        rede.eval()
        v_sum = 0.0
        with torch.no_grad():
            for ini in range(0, len(X_es), 32768):
                xb = torch.from_numpy(X_es[ini : ini + 32768]).to(device)
                yb = torch.from_numpy(y_es[ini : ini + 32768]).to(device)
                v_sum += float(F.binary_cross_entropy_with_logits(rede(xb), yb, reduction="sum").item())
        v_loss = v_sum / (len(X_es) * 3.0)
        if v_loss < melhor_loss:
            melhor_loss = v_loss
            melhor_estado = {k: v.detach().cpu().clone() for k, v in rede.state_dict().items()}

    rede.load_state_dict(melhor_estado)  # type: ignore[arg-type]
    rede.eval()

    logits_val = np.empty((len(X_val), 3), dtype=np.float32)
    with torch.no_grad():
        for ini in range(0, len(X_val), 32768):
            xb = torch.from_numpy(X_val[ini : ini + 32768]).to(device)
            logits_val[ini : ini + 32768] = rede(xb).cpu().numpy()

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in rede.state_dict().items()}

    def _bloco_pesos(pf: str) -> BlocoResidualPesos:
        return BlocoResidualPesos(
            w1=sd[f"{pf}.fc1.weight"].T,
            b1=sd[f"{pf}.fc1.bias"],
            ln1_g=sd[f"{pf}.ln1.weight"],
            ln1_b=sd[f"{pf}.ln1.bias"],
            w2=sd[f"{pf}.fc2.weight"].T,
            b2=sd[f"{pf}.fc2.bias"],
            ln2_g=sd[f"{pf}.ln2.weight"],
            ln2_b=sd[f"{pf}.ln2.bias"],
        )

    pesos = PesosMlpRaiosMultiHead(
        log_mask=log_mask.astype(np.float32),
        mediana=med,
        media=media,
        desvio=desvio,
        w_in=sd["in_fc.weight"].T,
        b_in=sd["in_fc.bias"],
        ln_in_g=sd["in_ln.weight"],
        ln_in_b=sd["in_ln.bias"],
        bloco1=_bloco_pesos("b1"),
        bloco2=_bloco_pesos("b2"),
        w_head=sd["head.weight"].T,
        b_head=sd["head.bias"],
        temperaturas=np.ones(3, dtype=np.float32),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pesos, logits_val


def _executar_cli() -> None:
    parser = argparse.ArgumentParser(description="Treina e exporta MLP Multi-Head ONNX de raios (6–168 h).")
    parser.add_argument("--dataset", type=Path, default=DATASET_PADRAO)
    parser.add_argument("--dir-saida", type=Path, default=DIR_MODELO_PADRAO)
    parser.add_argument("--epocas", type=int, default=14)
    parser.add_argument("--dim-oculta", type=int, default=128)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset de treino de raios não encontrado: {args.dataset}")

    df = pl.read_parquet(args.dataset)
    if "conv_log_cape_mean" not in df.columns:
        df = enriquecer_features_raios_7d(df)

    X = extrair_matriz_features_raios_7d(df)
    y = np.column_stack(
        [
            df["y_25km_n2"].to_numpy().astype(np.float32),
            df["y_15km_n2"].to_numpy().astype(np.float32),
            df["y_25km_n10"].to_numpy().astype(np.float32),
        ]
    )
    log_mask = mascara_log1p_features_raios_7d()
    folds = atribuir_folds_espaciais(df["latitude"].to_numpy(), df["longitude"].to_numpy(), n_folds=5)

    try:
        import torch

        usar_torch = True
        print(f"Motor de treino: PyTorch ({'CUDA' if torch.cuda.is_available() else 'CPU'}) | linhas={len(X):,}")
    except ImportError:
        usar_torch = False
        print(f"Motor de treino: NumPy puro | linhas={len(X):,}")

    # Validação cruzada espacial 5-Fold com early stopping interno espacial (10% dos blocos de treino)
    lats_arr = df["latitude"].to_numpy()
    lons_arr = df["longitude"].to_numpy()
    blocos_esp = (np.floor(lats_arr / 0.5).astype(np.int64) * 100_000 + np.floor(lons_arr / 0.5).astype(np.int64))
    logits_oof = np.zeros((len(X), 3), dtype=np.float32)
    pesos_prod: PesosMlpRaiosMultiHead | None = None

    for k in range(5):
        m_val = folds == k
        blocos_tr = np.unique(blocos_esp[~m_val])
        rng_es = np.random.default_rng(100 + k)
        es_blocos = set(rng_es.choice(blocos_tr, size=max(1, len(blocos_tr) // 10), replace=False).tolist())
        m_es = (~m_val) & np.isin(blocos_esp, list(es_blocos))
        m_tr = (~m_val) & (~m_es)
        if usar_torch:
            pesos_k, logits_val = _treinar_fold_torch_cuda(
                X[m_tr],
                y[m_tr],
                X[m_es],
                y[m_es],
                X[m_val],
                log_mask,
                dim_oculta=args.dim_oculta,
                epocas=args.epocas,
                batch_size=8192,
                semente=42 + k,
            )
        else:
            pesos_k = treinar_mlp_multihead_numpy(
                X[m_tr], y[m_tr], X[m_es], y[m_es], log_mask, dim_oculta=args.dim_oculta, epocas=args.epocas, semente=42 + k
            )
            from aresta_pipelines.raios.modelo_mlp_onnx import forward_mlp_numpy

            logits_val, _ = forward_mlp_numpy(X[m_val], pesos_k)
        logits_oof[m_val] = logits_val
        if k == 0:
            pesos_prod = pesos_k
        print(f"  Fold {k + 1}/5 concluído ({time.perf_counter() - t0:.1f}s)")

    # Ajusta temperaturas globais OOF e audita antes vs depois da calibração
    temps_oof = np.array([ajustar_temperatura_logits(logits_oof[:, j], y[:, j]) for j in range(3)], dtype=np.float32)
    probs_antes = 1.0 / (1.0 + np.exp(-np.clip(logits_oof, -40.0, 40.0)))
    probs_cal = 1.0 / (1.0 + np.exp(-np.clip(logits_oof / temps_oof, -40.0, 40.0)))

    metricas: dict[str, object] = {
        "n_linhas": int(len(X)),
        "temperaturas_oof": [round(float(t), 5) for t in temps_oof],
        "global_antes_temp_scaling": {
            "25km_n2": calcular_metricas_probabilisticas(y[:, 0], probs_antes[:, 0]),
            "15km_n2": calcular_metricas_probabilisticas(y[:, 1], probs_antes[:, 1]),
            "25km_n10": calcular_metricas_probabilisticas(y[:, 2], probs_antes[:, 2]),
        },
        "global_calibrado_5fold": {
            "25km_n2": calcular_metricas_probabilisticas(y[:, 0], probs_cal[:, 0]),
            "15km_n2": calcular_metricas_probabilisticas(y[:, 1], probs_cal[:, 1]),
            "25km_n10": calcular_metricas_probabilisticas(y[:, 2], probs_cal[:, 2]),
        },
        "faixas_ux_global": resumir_faixas_ux_observadas(probs_cal[:, 0], y[:, 0], y[:, 1], y[:, 2]),
    }

    if "tipo_ponto" in df.columns:
        m_picos = (df["tipo_ponto"] == "pico").to_numpy()
        metricas["picos_publicos_calibrado_5fold"] = {
            "25km_n2": calcular_metricas_probabilisticas(y[m_picos, 0], probs_cal[m_picos, 0]),
            "15km_n2": calcular_metricas_probabilisticas(y[m_picos, 1], probs_cal[m_picos, 1]),
            "25km_n10": calcular_metricas_probabilisticas(y[m_picos, 2], probs_cal[m_picos, 2]),
            "faixas_ux": resumir_faixas_ux_observadas(
                probs_cal[m_picos, 0], y[m_picos, 0], y[m_picos, 1], y[m_picos, 2]
            ),
        }

    assert pesos_prod is not None
    pesos_calibrados = PesosMlpRaiosMultiHead(
        log_mask=pesos_prod.log_mask,
        mediana=pesos_prod.mediana,
        media=pesos_prod.media,
        desvio=pesos_prod.desvio,
        w_in=pesos_prod.w_in,
        b_in=pesos_prod.b_in,
        ln_in_g=pesos_prod.ln_in_g,
        ln_in_b=pesos_prod.ln_in_b,
        bloco1=pesos_prod.bloco1,
        bloco2=pesos_prod.bloco2,
        w_head=pesos_prod.w_head,
        b_head=pesos_prod.b_head,
        temperaturas=temps_oof,
    )

    manifesto = exportar_pacote_modelo_raios_v1(
        pesos=pesos_calibrados,
        nomes_features=COLUNAS_FEATURES_RAIOS_7D,
        X_auditoria=X[:2048],
        metricas_5fold=metricas,
        dir_saida=args.dir_saida,
    )
    print(json.dumps({"manifesto": manifesto, "metricas_resumo": metricas["global_calibrado_5fold"]}, indent=2, ensure_ascii=False))


def main() -> None:
    executar_com_guarda_sentry(
        _executar_cli,
        dsn=os.environ.get("SENTRY_DSN"),
        servico=SERVICO_SENTRY_RAIOS,
        contexto="cli_treinar_previsao_raios_v1",
    )


if __name__ == "__main__":
    main()
