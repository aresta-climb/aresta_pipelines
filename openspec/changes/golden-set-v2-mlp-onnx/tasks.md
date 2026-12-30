# Plano de Tarefas — Golden Set v2 (`MLP Residual Multi-Head ONNX`) e Núcleo Compartilhado ONNX

## 1. Biblioteca Compartilhada `modelos_onnx` e Documentação da Arquitetura
- [x] 1.1 (Red→Green) Criar `src/aresta_pipelines/modelos_onnx/nucleo_mlp_onnx_test.py` e implementar `src/aresta_pipelines/modelos_onnx/nucleo_mlp_onnx.py` com primitivas ONNX opset 17 (`IsNaN`, âncoras dinâmicas ponderadas por precisão, `LayerNorm + SiLU`, blocos residuais), inferência CPU `onnxruntime`, auditoria de paridade/invariantes, `Temperature Scaling` e particionamento 5-Fold Espaço-Temporal (`±2 d` embargo) em 100% de cobertura.
- [x] 1.2 Escrever a documentação arquitetural completa co-locada `src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md` (100% PT-BR, zero ASCII art, com diagramas Mermaid, contrato `IsNaN`, âncoras dinâmicas, *Structured Dropout*, invariantes físicos e governança de retreinamento).

## 2. Fusão Areal Unificada v2 (`MLP Residual Multi-Head ONNX`, Zero `XGBoost`)
- [x] 2.1 (Red→Green) Refatorar `src/aresta_pipelines/observacoes/fusao_areal_5fold_test.py` e `src/aresta_pipelines/observacoes/fusao_areal_5fold.py` substituindo `XGBoost Hurdle` pelo modelo unificado `MLP Residual Multi-Head ONNX v2` (`18` features puras preservando `NaN`, *Structured Sensor Dropout*, *Temperature Scaling* e Jensen condicionais a `IsNaN(merge_mm)`, monotonicidade estrutural no grafo, avaliação 5-Fold Espaço-Temporal `±2 d` + Espacial e observabilidade Sentry sob `INPE MERGE = NaN`).

## 3. Orquestrador Golden Set v2, Correções Estruturais e CLI
- [x] 3.1 (Red→Green) Atualizar `src/aresta_pipelines/observacoes/orquestrador_observacoes_test.py` e `src/aresta_pipelines/observacoes/orquestrador_observacoes.py` para `construir_golden_set_v2`: `GOES-19 GLM` para todas as estações públicas (`INMET + CEMADEN + picos`, zero `residencia_camera`), `NaN` autêntico em blocos `6 h` incompletos, lags contíguos `t - 6 h` antes do join e inferência operacional unificada via `.onnx` + `combinado_hibrido_v2`.
- [x] 3.2 Substituir `scripts/construir_golden_set_v1.py` por `scripts/construir_golden_set_v2.py` (corte limpo com guarda Sentry e suporte a GPU `torch` opcional + fallback NumPy puro).

## 4. Fichas Técnicas, Guardiões de Arquitetura, Materialização Local e Verificação
- [x] 4.1 Criar as Fichas Técnicas co-locadas v2 (`combinado_areal_0p10_v2.md`, `combinado_hibrido_v2.md`, `mlp_residual_onnx_v2.md`), remover as fichas legadas substituídas (`combinado_areal_0p10_v1.md`, `combinado_hibrido_v1.md`, `xgboost_hurdle_causal_v1.md`, `mlp_residual_onnx_v1.md`) e atualizar `tests/validador_fichas_tecnicas.py` + `_test.py` e `README.md`.
- [x] 4.2 Publicar localmente (gitignored) o artefato validado `dados/modelos/golden_set_v2/combinado_areal_v2_mlp_onnx.onnx`, `manifesto.json` e `FICHA_TECNICA.md` a partir do artefato auditado na GPU e copiar as fichas para `dados/parquet/observacoes_limpas/{combinado_areal_0p10_v2,combinado_hibrido_v2}/`.
- [x] 4.3 Executar `openspec validate --change golden-set-v2-mlp-onnx`, `pytest --cov=aresta_pipelines --cov=tests --cov-fail-under=100`, `ruff check src scripts tests`, abrir PR com commit DCO (`-s`), verificar CI verde e aprovar/mergear via `/aprovar`.
