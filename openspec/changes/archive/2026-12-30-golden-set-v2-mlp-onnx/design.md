# Design Técnico — Golden Set v2 (`MLP Residual Multi-Head ONNX`) e Núcleo Compartilhado ONNX

## 1. Arquitetura Modular (`Library-First`)

A mudança introduz uma biblioteca pequena e coesa de primitivas ONNX opset 17 (`modelos_onnx`) reutilizável por toda a suíte meteorológica do `aresta_pipelines` (`Golden Set v2`, `Secagem v1`, `Chuva 7d v1` e `Raios v2`), seguida do corte limpo do módulo `observacoes/` para o Golden Set v2:

```mermaid
flowchart TD
    M["src/aresta_pipelines/modelos_onnx/"] --> N["nucleo_mlp_onnx.py\nPrimitivas ONNX opset 17 + IsNaN + Âncora Dinâmica\nInferência CPU ORT + Auditoria + CV Espaço-Temporal"]
    M --> DOC["arquitetura_mlp_multihead_onnx.md\nGuia humano completo da família MLP ONNX"]
    N --> F["src/aresta_pipelines/observacoes/fusao_areal_5fold.py\nMLP Residual Multi-Head ONNX v2 (18 features puras)\nZero XGBoost em runtime"]
    F --> O["src/aresta_pipelines/observacoes/orquestrador_observacoes.py\nGolden Set v2: GLM p/ todas estações + lags contíguos + NaN real"]
    O --> H["combinado_hibrido.py\nResidual Kriging/IDW -> combinado_hibrido_v2"]
    O --> CLI["scripts/construir_golden_set_v2.py\nEntrypoint idempotente com guarda Sentry"]
```

## 2. Grafo ONNX Unificado (`combinado_areal_v2_mlp_onnx.onnx`, opset 17)

1. **Entrada única:** tensor `features` `float32[batch, 18]` preservando `NaN` real nos `9` canais de sensores (`merge_mm`, `merge_lag1_mm`, `pardig_mm`, `pardig_lag1_mm`, `imerg_mm`, `imerg_lag1_mm`, `imerg_qualidade`, `glm_flashes_25km`, `glm_lag1_25km`) + `9` canais finitos de contexto (`sin_hora_utc`, `cos_hora_utc`, `latitude`, `longitude`, `5` macro-regiões `N, NE, CO, SE, S`).
2. **Pré-processamento + máscara `IsNaN` no grafo:** `IsNaN(features)` → imputação pela mediana via `Where` → `log1p(Clip(x, 0))` nos `8` canais positivos assimétricos (`merge/pardig/imerg/glm` e lags) → padronização `z-score` limitada a `[-10, 10]` → concatenação `[x_norm, is_nan_float]` (`36` canais).
3. **Backbone residual (`H = 128` em produção; parametrizável em testes):** projeção `36 -> H + LayerNorm + SiLU` + `2` blocos residuais (`Linear + LayerNorm + SiLU + Linear + LayerNorm + skip + SiLU`).
4. **Cabeças calibradas e invariantes físicos nativos no grafo (`4` saídas `[batch, 4]` = `chuva_mm, p02, p2, p10`):**
   - Extração do bit `merge_ausente = IsNaN(features[:, 0])` diretamente no grafo (`Slice` + `IsNaN`);
   - *Temperature Scaling* condicional via `Where(merge_ausente, T_sem_merge, T_com_merge)` antes de `Sigmoid`;
   - Monotonicidade estrutural via `Clip(0, 1)` e `Min`: `p2 = Min(p2_raw, p02)` e `p10 = Min(p10_raw, p2)`;
   - Cabeça Hurdle de intensidade com fator de Jensen condicional `fj_eff = Where(merge_ausente, fj_sem_merge, fj_com_merge)`: `chuva_mm = p02 * (Exp(Clip(Softplus(z_int), 0, 6.2)) - 1) * fj_eff`.

## 3. Correções Estruturais no Orquestrador (`observacoes/`)

| Defeito v1 | Correção Estrutural v2 |
| :--- | :--- |
| `GOES-19 GLM` restrito a `INMET + picos` (`1,44M` blocos CEMADEN zerados) | Alvos públicos de `raios_glm_horario_v1` incluem **INMET + CEMADEN + 32 picos** (com filtro explícito `origem != 'residencia_camera'`). |
| `*_lag1_*` via `.shift(1).over("alvo_id")` após join das estações | Lags `t - 6 h` calculados via `LEFT JOIN` temporal exato (`bloco_6h_utc - 6 h`) sobre a grade satelital completa antes do join com estações. |
| Blocos incompletos preenchidos com `0.0` silencioso | Blocos `6 h` com contagem incompleta (`MERGE < 6 h`, `PARDIG` com horas incompletas na `mascara_integridade_horaria`, `GLM < 6 h`) marcados explicitamente como `NaN` (nunca `0.0`). |
| `XGBoost Hurdle` em 2 perfis (`8` arquivos `.ubj`) | Substituído em corte limpo pelo `.onnx` único (`287 KB`) em `onnxruntime` CPU; `INPE MERGE` ausente aciona alerta `warning` ao Sentry mantendo o mesmo arquivo `.onnx`. |

## 4. Estratégia de Testes e Observabilidade

- **Zero mocks internos (`AGENTS.md` Princípio V):** todos os testes em `nucleo_mlp_onnx_test.py`, `fusao_areal_5fold_test.py` e `orquestrador_observacoes_test.py` usam grafos ONNX reais, `onnxruntime` CPU real, DuckDB/Polars em `tmp_path` real e `ServidorHttpFake` local para validar o envio de alerta Sentry quando `INPE MERGE` está ausente.
- **100% de cobertura comportamental** (`pytest --cov=aresta_pipelines --cov=tests --cov-fail-under=100`) sem import de `torch` nem `xgboost` em `src/aresta_pipelines/`.
- **Validação de Fichas Técnicas em CI:** `tests/validador_fichas_tecnicas.py` passa a validar as 9 fichas do Golden Set v2, a ficha de raios e a presença/conformidade de `src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md`.
