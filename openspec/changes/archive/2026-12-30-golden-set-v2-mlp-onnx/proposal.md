# Proposta — Golden Set Observacional v2 (`MLP Residual Multi-Head ONNX` Unificado) e Núcleo Compartilhado ONNX

## Por quê (Problema e Evidência Científica)

O Golden Set Observacional v1 (`combinado_areal_0p10_v1` / `combinado_hibrido_v1`) utilizava dois perfis separados de `XGBoost Two-Stage Hurdle` (`8` arquivos `.ubj`, `3,09 MB`) mais uma MLP ONNX opcional simplificada, além de apresentar três defeitos estruturais descobertos na auditoria pós-v1:
1. `GOES-19 GLM` era calculado apenas para `INMET + 32 picos`, zerando `1,44 milhão` de blocos do `CEMADEN` (`176.328` eventos elétricos reais perdidos);
2. Os lags `t - 6 h` usavam `.shift(1)` após o join das estações, puxando satélites de dias anteriores quando havia falhas de estação, enquanto blocos incompletos recebiam `0,0` silencioso em vez de `NaN`;
3. A manutenção de dois pipelines separados (`com_merge` e `satelite_puro`) e da dependência operacional de `xgboost` impunha `10,8×` mais peso em disco e nenhuma resiliência nativa a lacunas `404` do `PARDIG-NRT` ou quedas isoladas de `IMERG`/`GLM`.

Em validação cruzada estrita **5-Fold Espaço-Temporal (`embargo ±2 dias`)** e na ponte histórica **5-Fold Espacial (`1,58M` blocos)** sobre o Recorte A corrigido, um **único artefato `combinado_areal_v2_mlp_onnx.onnx` (`287,3 KB`)** com máscara explícita `IsNaN` no grafo ONNX opset 17, *Structured Sensor Dropout*, *Temperature Scaling* e fator de Jensen condicionais a `IsNaN(merge_mm)` e invariantes físicos estruturais **venceu o `XGBoost Hurdle v1` nas 5 macro-regiões do Brasil** (`r = 0,8757 / MAE = 0,5133 mm` vs `0,8701 / 0,5256 mm` em ET; `r = 0,8854 / viés = 0,9997×` em espacial), superou o especialista dedicado `satelite_puro` automaticamente sob `MERGE = NaN`, resistiu a quedas `PARDIG = 404` (`r = 0,8647`, `viés = 0,999×`) e elevou o `combinado_hibrido_v2` em todas as faixas de distância (`r = 0,8964` em `6 h` e `0,9222` em `24 h`, `-2,9%` MAE).

## O que muda (Corte Limpo conforme `AGENTS.md`)

### Dentro de escopo
1. **Novo pacote compartilhado `src/aresta_pipelines/modelos_onnx/`:**
   - Biblioteca `nucleo_mlp_onnx.py` (100% independente de `PyTorch`, pura em `NumPy + ONNX + onnxruntime + SciPy`) encapsulando construção de grafos ONNX opset 17 (`ir_version = 9`), pré-processamento + máscara `IsNaN`, blocos residuais (`Linear + LayerNorm + SiLU`), âncoras dinâmicas ponderadas por precisão re-normalizadas sobre `~IsNaN`, inferência CPU 1-thread em mini-lotes, auditoria de paridade/invariantes, *Temperature Scaling* e particionamento **5-Fold Espaço-Temporal com embargo `±2 dias`**.
   - **Documentação arquitetural completa co-locada (`src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md`):** guia legível por humanos explicando a arquitetura unificada `MLP Multi-Head ONNX` usada em toda a suíte meteorológica do Aresta Climb (por que vence GBDTs em CV espaço-temporal e alta montanha, resiliência nativa a `NaN`, âncoras dinâmicas, *Structured Sensor/Model Dropout*, invariantes físicos no grafo e política de retreinamento em 12 meses).
2. **Corte limpo do Golden Set Observacional para v2 (`src/aresta_pipelines/observacoes/`):**
   - Substituir `XGBoost Hurdle` (`com_merge`/`satelite_puro`) em `fusao_areal_5fold.py` pela **`MLP Residual Multi-Head ONNX v2`** unificada (`18` entradas causais puras preservando `NaN` real, zero `sin_doy/cos_doy`, *Structured Sensor Dropout*, monotonicidade `0 <= p10 <= p2 <= p02 <= 1` e `chuva_mm >= 0` no grafo ONNX, remoção completa de `xgboost` da trilha de produção/inferência).
   - Corrigir `orquestrador_observacoes.py`: `GOES-19 GLM` para **todas as estações públicas (`INMET + CEMADEN + 32 picos`, zero `residencia_camera`)**, preservação de `NaN` autêntico em blocos `6 h` incompletos (`MERGE`, `PARDIG` via máscara de integridade, `GLM`) e lags contíguos `t - 6 h` sobre a grade completa antes do join das estações.
   - Atualizar CLI para `scripts/construir_golden_set_v2.py` (substituindo `v1` em corte limpo) e atualizar as Fichas Técnicas co-locadas (`combinado_areal_0p10_v2.md`, `combinado_hibrido_v2.md`, `mlp_residual_onnx_v2.md`) + `tests/validador_fichas_tecnicas.py`.
3. **Aderência integral ao `AGENTS.md`:** 100% em PT-BR, zero ASCII art, TDD (Red-Green-Refactor), espelhamento 1:1 (`_test.py`), 100% de cobertura comportamental, zero mocks internos, observabilidade Sentry em contingência `INPE MERGE = NaN` e cabeçalhos SPDX `MPL-2.0`.

### Fora de escopo
- Modelos de consenso de previsão 7d de chuva e secagem (tratados na mudança seguinte `consenso-chuva-secagem-onnx-v1` — Fase 4B).
- Refresh v2 do modelo de previsão de raios 7d (tratado na mudança seguinte `previsao-raios-onnx-v2` — Fase 4C).
- Alterações de contrato público (`aresta_api`), backend de borda (`aresta_backend`) ou aplicativo (`aresta_app`).
