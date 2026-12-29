# Ficha Técnica — `xgboost_hurdle_causal_v1`

## Objetivo

Servir como o **motor principal em Python/CPU** de fusão multi-fonte para o dataset `combinado_areal_0p10_v1`, entregando a máxima acurácia comprovada em validação cruzada espacial 5-Fold (`r = 0,890` em `6 h` / `0,916` em `24 h`) com baixa latência em CPU e perfil de contingência automático (`satelite_puro`) monitorado no Sentry.

## Fontes de Entrada

- **Perfil `com_merge` (padrão):** `merge_mm`, `merge_lag1_mm`, `pardig_mm`, `pardig_lag1_mm`, `glm_flashes_25km`, `glm_lag1_25km` + contexto (`sin/cos hora UTC`, `latitude`, `longitude`, `macro_regiao`).
- **Perfil `satelite_puro` (contingência):** `pardig_mm`, `pardig_lag1_mm`, `imerg_mm`, `imerg_lag1_mm`, `imerg_qualidade`, `glm_flashes_25km`, `glm_lag1_25km` + contexto espaço-temporal.

## Regras de Limpeza e Método

1. **Arquitetura Two-Stage Hurdle Causal (`fusao_areal_5fold.py`):**
   - **Estágio 1 (Classificação probabilística):** 3 classificadores `XGBClassifier` (`tree_method="hist"`, `max_depth=5`) estimando `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm` com garantia estrita de monotonicidade (`p10 <= p2 <= p02`).
   - **Estágio 2 (Intensidade condicional):** 1 regressor `XGBRegressor` treinado em `log1p(chuva_mm)` sobre os blocos chuvosos (`>= 0,2 mm`), recomposto via `prob_chuva_0p2mm * expm1(pred_log)`.
2. **Validação anti-vazamento:** `GroupKFold(5)` por blocos espaciais `0,5° × 0,5°`; os artefatos finais são serializados atomicamente em formato binário compacto `.ubj` + `manifesto.json`.
3. **Observabilidade:** se `merge_disponivel=False` em inferência operacional, o módulo troca para `satelite_puro`, marca `modo_fusao = "satelite_puro"` e reporta o acionamento ao Sentry (`nivel="warning"`).

## Métricas Validadas Out-of-Fold

- **Execução reproduzida no Recorte A (`construir_golden_set_v1.py`, `1.581.175` blocos `6 h` OOF 5-Fold, 120 árvores, `max_depth=6` + correção de Jensen/Duan):** `com_merge` (`r = 0,8783`, `MAE geral = 0,5003 mm`, **`viés = 0,9940×`**) e contingência `satelite_puro` (`r = 0,7967`, `MAE geral = 0,7538 mm`, **`viés = 0,9953×`**).
- **Benchmark estendido 5-Fold (`6 h` / `24 h`):** até `r = 0,890 / 0,916`, `CSI ≥ 2 mm (6 h) = 0,708`, `CSI ≥ 10 mm (24 h) = 0,720`, `MAE ≥ 1 mm = 2,99 / 4,32 mm`, `ECE = 0,0018`.
- **Custo operacional em CPU:** artefato total `~4,4 MB`, inferência em **`0,76 ms` nos 32 picos** (1 thread) e **`21,3 ms` para 10.000 linhas** (4 threads — ~7× mais rápido que LightGBM no mesmo lote).

## Limitações Conhecidas

- Exige o extra opcional `[ml]` (`xgboost`, `scikit-learn`) instalado para treino e inferência em Python (mantido fora do `uv sync --frozen --no-dev` da coleta recorrente de 30 min).
- Para ambientes serverless ou edge ultraleves sem runtime XGBoost, utilize o exportador opcional `mlp_residual_onnx_v1`.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
