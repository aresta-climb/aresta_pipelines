# Ficha Técnica — `mlp_residual_onnx_v2` (`combinado_areal_v2_mlp_onnx.onnx`)

## Objetivo

Especificar o artefato neural compacto e único (`287,3 KB`, ONNX `opset 17`, `ir_version = 9`) que substitui os dois perfis `XGBoost Hurdle` (`8` arquivos `.ubj`, `3,09 MB`) como motor oficial de fusão observacional areal do Golden Set v2 em CPU (`onnxruntime`), sem `PyTorch` nem `XGBoost` em produção.

## Fontes de Entrada

Tensor único `features` `float32[batch, 18]` na ordem exata de `COLUNAS_FEATURES_FUSAO_V2` (`aresta_pipelines.observacoes.fusao_areal_5fold`):
1. `9` canais de sensores preservando `NaN` autêntico: `merge_mm`, `merge_lag1_mm`, `pardig_mm`, `pardig_lag1_mm`, `imerg_mm`, `imerg_lag1_mm`, `imerg_qualidade`, `glm_flashes_25km`, `glm_lag1_25km`.
2. `9` canais finitos de contexto: `sin_hora_utc`, `cos_hora_utc`, `latitude`, `longitude`, `macro_N`, `macro_NE`, `macro_CO`, `macro_SE`, `macro_S`.

Saída única: tensor `previsoes_4cabecas` `float32[batch, 4]` = `[chuva_mm, prob_chuva_0p2mm, prob_chuva_2mm, prob_chuva_10mm]`.

## Método

Detalhes arquiteturais completos em [arquitetura_mlp_multihead_onnx.md](../modelos_onnx/arquitetura_mlp_multihead_onnx.md):
1. **Pré-processamento + máscara `IsNaN` no grafo ONNX:** imputação pela mediana de treino via `Where`, `log1p` nos `8` canais de chuva/raios, padronização `z-score` limitada a `[-10, 10]` e concatenação explícita `[x_norm, is_nan_float]` (`36` canais).
2. **Backbone Residual:** `Linear(36 -> 128) + LayerNorm + SiLU` seguido de `2` blocos residuais (`128 -> 128`) treinados com *Structured Sensor Dropout* (`22%` queda `MERGE`, `10%` `PARDIG`, `10%` `IMERG`, `12%` `GLM`, `6%` `MERGE+GLM`).
3. **Calibração e Invariantes Físicos Estruturais no Grafo:** *Temperature Scaling* condicional (`T_com_merge` vs `T_sem_merge`) e fator de Jensen condicional (`fj_com_merge` vs `fj_sem_merge`) selecionados por `Where(IsNaN(merge_mm), ...)`, monotonicidade via `Min` (`0 <= p10 <= p2 <= p02 <= 1`) e cabeça Hurdle `chuva_mm = Clip(p02 * (Exp(Clip(Softplus(z_int), 0, 6.2)) - 1) * fj_eff, 0, inf)`.

## Métricas Validadas Out-of-Fold

Auditoria independente em `onnxruntime` CPU single-thread (zero `PyTorch`) vs `XGBoost Hurdle v1` (`8 × .ubj`):

| Indicador de Produção / Auditoria | `MLP ONNX v2` (`1` arq.) | `XGBoost Hurdle v1` (`8` arqs.) | Vantagem |
| :--- | :---: | :---: | :---: |
| **Tamanho em disco** | **`287,29 KB`** | `3.093,75 KB` | **`10,77×` menor** |
| **Carregamento frio (cold load)** | **`3,97 ms`** | `49,45 ms` | **`12,46×` mais rápido** |
| **Latência CPU — `1` ponto / `32` picos** | **`0,032 ms` / `0,092 ms`** | `0,878 ms` / `0,499 ms` | **`27,3×` / `5,4×` mais rápido** |
| **Paridade máxima PyTorch vs ORT (`6` cenários `NaN`)** | **`≤ 2,14 × 10⁻⁴`** | N/A | Determinístico (`0` nós aleatórios) |
| **Violações físicas (`6` cenários + OOF completo)** | **`0` / `0`** | Pós-processamento externo | Garantido no grafo ONNX |

## Limitações Conhecidas

- Requer ao menos `1` das `3` fontes de chuva (`MERGE`, `PARDIG` ou `IMERG`) finita para estimativa informativa; se `100%` dos sensores entrarem como `NaN`, o grafo permanece finito e livre de erro mas converge para a climatologia de fundo.
- Sem harmônicos anuais (`sin_doy/cos_doy`) até o acúmulo de `12` meses completos no Data Lake v2.

## Comando de Reprodução

```powershell
uv run --no-sync python -u scripts/construir_golden_set_v2.py
```
