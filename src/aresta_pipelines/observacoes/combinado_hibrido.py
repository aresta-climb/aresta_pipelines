# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Camada pontual `combinado_hibrido_v1` via Residual Kriging / IDW sobre `combinado_areal_0p10_v1`.

Refina a estimativa areal de `0,10°` usando exclusivamente pluviômetros saudáveis vizinhos de
`combinado_pontual_v1` com decaimento exponencial calibrado pelo semivariograma empírico
(`L = 5,5 km`, efeito pepita `53%`), encolhendo analiticamente para zero acima de `~10 km` e
preservando avaliação estritamente *leave-station-out* nas estações.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from aresta_pipelines.observacoes.golden_label_glm import RAIO_TERRA_KM

ALCANCE_EXPONENCIAL_KM = 5.5
EFEITO_PEPITA_PADRAO = 0.53
RAIO_BUSCA_MAX_KM = 30.0
MAX_VIZINHOS_PADRAO = 8


def _latlon_xyz(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_r = np.deg2rad(lats.astype(np.float64))
    lon_r = np.deg2rad(lons.astype(np.float64))
    cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def _corda_de_km(dist_km: float) -> float:
    return 2.0 * math.sin(dist_km / (2.0 * RAIO_TERRA_KM))


def _km_de_corda(corda: np.ndarray) -> np.ndarray:
    return 2.0 * RAIO_TERRA_KM * np.arcsin(np.clip(corda * 0.5, 0.0, 1.0))


def construir_combinado_hibrido_v1(
    alvos: pl.DataFrame,
    vizinhos: pl.DataFrame,
    alcance_km: float = ALCANCE_EXPONENCIAL_KM,
    efeito_pepita: float = EFEITO_PEPITA_PADRAO,
    raio_busca_km: float = RAIO_BUSCA_MAX_KM,
    max_vizinhos: int = MAX_VIZINHOS_PADRAO,
    excluir_propria_estacao: bool = True,
) -> pl.DataFrame:
    """Combina `combinado_areal_0p10_v1` e resíduos locais de `combinado_pontual_v1` via Residual Kriging/IDW."""
    teto_peso = 1.0 - efeito_pepita
    corda_max = _corda_de_km(raio_busca_km)
    partes_saida: list[pl.DataFrame] = []

    viz_por_instante = {
        inst[0]: grupo for inst, grupo in vizinhos.group_by(["instante_utc"], maintain_order=True)
    }

    for (instante,), grupo_alvos in alvos.group_by(["instante_utc"], maintain_order=True):
        n_a = grupo_alvos.height
        chuva_areal = grupo_alvos["chuva_areal_mm"].cast(pl.Float64).to_numpy()
        p02_areal = grupo_alvos["prob_areal_0p2mm"].cast(pl.Float64).to_numpy()
        p2_areal = grupo_alvos["prob_areal_2mm"].cast(pl.Float64).to_numpy()
        p10_areal = grupo_alvos["prob_areal_10mm"].cast(pl.Float64).to_numpy()

        chuva_out = chuva_areal.copy()
        p02_out = p02_areal.copy()
        p2_out = p2_areal.copy()
        p10_out = p10_areal.copy()
        peso_out = np.zeros(n_a, dtype=np.float64)
        dist_min_out: list[float | None] = [None] * n_a

        grupo_viz = viz_por_instante.get(instante)
        if grupo_viz is not None and grupo_viz.height > 0:
            v_ids = grupo_viz["estacao_id"].to_list()
            v_xyz = _latlon_xyz(grupo_viz["latitude"].to_numpy(), grupo_viz["longitude"].to_numpy())
            v_obs = grupo_viz["chuva_obs_mm"].cast(pl.Float64).to_numpy()
            v_res = v_obs - grupo_viz["chuva_areal_mm"].cast(pl.Float64).to_numpy()
            v_r02 = (v_obs >= 0.2).astype(np.float64) - grupo_viz["prob_areal_0p2mm"].cast(pl.Float64).to_numpy()
            v_r2 = (v_obs >= 2.0).astype(np.float64) - grupo_viz["prob_areal_2mm"].cast(pl.Float64).to_numpy()
            v_r10 = (v_obs >= 10.0).astype(np.float64) - grupo_viz["prob_areal_10mm"].cast(pl.Float64).to_numpy()

            arvore = cKDTree(v_xyz)
            a_ids = grupo_alvos["alvo_id"].to_list()
            a_xyz = _latlon_xyz(grupo_alvos["latitude"].to_numpy(), grupo_alvos["longitude"].to_numpy())
            cand_listas = arvore.query_ball_point(a_xyz, r=corda_max)

            for i, cands in enumerate(cand_listas):
                if excluir_propria_estacao:
                    cands = [j for j in cands if v_ids[j] != a_ids[i]]
                if not cands:
                    continue
                idx_arr = np.asarray(cands, dtype=np.int64)
                dists = _km_de_corda(np.linalg.norm(v_xyz[idx_arr] - a_xyz[i], axis=1))
                ordem = np.argsort(dists)[:max_vizinhos]
                idx_sel = idx_arr[ordem]
                d_sel = dists[ordem]

                pesos = teto_peso * np.exp(-d_sel / alcance_km)
                soma_p = float(np.sum(pesos))
                alpha = min(teto_peso, float(1.0 - np.prod(1.0 - pesos)))
                peso_out[i] = alpha
                dist_min_out[i] = float(d_sel[0])

                chuva_out[i] = max(0.0, chuva_areal[i] + alpha * float(np.sum(pesos * v_res[idx_sel]) / soma_p))
                p02_i = float(np.clip(p02_areal[i] + alpha * float(np.sum(pesos * v_r02[idx_sel]) / soma_p), 0.0, 1.0))
                p2_i = min(
                    p02_i,
                    float(np.clip(p2_areal[i] + alpha * float(np.sum(pesos * v_r2[idx_sel]) / soma_p), 0.0, 1.0)),
                )
                p10_i = min(
                    p2_i,
                    float(np.clip(p10_areal[i] + alpha * float(np.sum(pesos * v_r10[idx_sel]) / soma_p), 0.0, 1.0)),
                )
                p02_out[i], p2_out[i], p10_out[i] = p02_i, p2_i, p10_i

        partes_saida.append(
            grupo_alvos.select(["alvo_id", "latitude", "longitude", "instante_utc"]).with_columns(
                pl.Series("chuva_mm", chuva_out, dtype=pl.Float64),
                pl.Series("prob_chuva_0p2mm", p02_out, dtype=pl.Float64),
                pl.Series("prob_chuva_2mm", p2_out, dtype=pl.Float64),
                pl.Series("prob_chuva_10mm", p10_out, dtype=pl.Float64),
                pl.Series("peso_residual", peso_out, dtype=pl.Float64),
                pl.Series("dist_vizinho_mais_proximo_km", dist_min_out, dtype=pl.Float64),
            )
        )

    return pl.concat(partes_saida)
