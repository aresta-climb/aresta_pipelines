# Design Técnico — Refresh Previsão de Raios 7d v2 (`MLP Wide & Deep Multi-Head ONNX`)

## 1. Alinhamento Unificado à Família `MLP Multi-Head ONNX`

A Fase 4C conclui a unificação dos `5` modelos meteorológicos do Aresta Climb sob `src/aresta_pipelines/modelos_onnx/nucleo_mlp_onnx.py` e o conjunto canônico de `12` pilares:

```mermaid
flowchart TD
    IN["features [batch, 96] float32\n12 pilares canônicos + ifs025 CAPE\n(NaN nativo, zero ARPEGE/CMA, zero sin_doy)"] --> NAN["IsNaN + Pré-processamento + Âncoras Dinâmicas\nlog1p(CAPE) e log1p(prec) sobre fontes vivas"]
    NAN --> WD["Wide Linear + Backbone Residual Deep (2 blocos)\nTreinado com Structured Model Dropout (WN3/ECMWF/ICON/GFS)"]
    WD --> CAL["Temperature Scaling Condicional a IsNaN(wn3_chuva_sum)\nWhere(wn3_nan, T_sem_wn3, T_com_wn3)"]
    CAL --> INV["Invariantes Estruturais de Inclusão no Grafo ONNX:\np25 = Clip(Sigmoid(z0/T0), 0, 1)\np15 = Min(Clip(Sigmoid(z1/T1), 0, 1), p25)\np10 = Min(Clip(Sigmoid(z2/T2), 0, 1), p25)"]
```

## 2. Contrato de Produção (`mlp_raios_multihead_7d_v2.onnx`, `403,2 KB`)

- **Input:** `features [batch, 96]` `float32` na ordem exata de `COLUNAS_FEATURES_RAIOS_7D_V2` (`wn3` `0..14`, `aifs_ens` `15..19`, `ifs_ens` `20..24`, `gefs` `25..30`, `ecmwf_ifs` `31..39`, `ifs025` `40..41`, `icon` `42..53`, `gfs` `54..63`, `ukmo` `64..69`, `aifs_single` `70..75`, `aicon` `76..80`, `aigfs` `81..84`, `hgefs` `85..89`, contexto `90..95`).
- **Output:** `probs_3alvos [batch, 3]` `float32` = `[prob_raio_25km_n2, prob_raio_15km_n2, prob_tempestade_forte_25km_n10]`.
- **Observabilidade:** `prever_raios_operacional_onnx` detecta `IsNaN(wn3_chuva_sum)` (índice `0`), rotula `modo_previsao = "mlp_onnx_v2_sem_wn3"` e reporta aviso ao Sentry (`contexto="previsao_raios_v2_wn3_ausente"`), executando normalmente no mesmo `.onnx`.
- **Compatibilidade UX:** `classificador_ux_raios.py` mantém integralmente o contrato calibrado de 4 níveis (`Baixo/Atenção/Alto/Muito Alto`), bandeira de tempestade forte e *Alpine Start* (`06h–18h BRT`).
