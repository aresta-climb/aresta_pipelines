# Plano de Tarefas — Consenso Unificado de Chuva 7d e Secagem 7d (`MLP Wide & Deep Multi-Head ONNX v1`)

## 1. Catálogo Canônico e Física Termodinâmica
- [x] 1.1 (Red→Green) Criar `src/aresta_pipelines/consenso/pilares_canonicos_test.py` e implementar `src/aresta_pipelines/consenso/pilares_canonicos.py` com os `12` pilares canônicos, os contratos exatos (`86` Secagem, `107` Chuva `6 h`, `86` Chuva `24 h`), extrator fail-fast `NaN`-safe, Magnus `UR`/`VPD` e radiação astronômica `TOA 3 h` (100% cobertura).

## 2. Consenso de Secagem 7d v1 (`MLP Wide & Deep Multi-Head ONNX`)
- [x] 2.1 (Red→Green) Criar `src/aresta_pipelines/consenso/consenso_secagem_onnx_test.py` e implementar `src/aresta_pipelines/consenso/consenso_secagem_onnx.py` com âncoras dinâmicas físicas no grafo ONNX opset 17, ramo *Wide* sem clipping + *Deep* residual, invariantes físicos no grafo (`Td <= T`, `W >= 0`, `0 <= Rad <= TOA`), treino NumPy com *Structured Model Dropout* e inferência CPU com alerta Sentry sob `WN3 = NaN`.

## 3. Consenso de Chuva 7d v1 (`6 h` e `24 h BRT` — `MLP Wide & Deep Residual Multi-Head ONNX`)
- [x] 3.1 (Red→Green) Criar `src/aresta_pipelines/consenso/consenso_chuva_onnx_test.py` e implementar `src/aresta_pipelines/consenso/consenso_chuva_onnx.py` suportando `6 h` (`107` cols) e `24 h` (`86` cols), âncora dinâmica de chuva, *Temperature Scaling* e Jensen condicionais a `IsNaN(wn3_imerg)`, monotonicidade estrutural no grafo e inferência CPU com alerta Sentry sob `WN3 = NaN`.

## 4. Fichas Técnicas Co-locadas, CLIs, Publicação Local e Verificação CI
- [x] 4.1 Escrever as Fichas Técnicas co-locadas (`consenso_secagem_v1_mlp_onnx.md`, `consenso_chuva_6h_v1_mlp_onnx.md`, `consenso_chuva_24h_v1_mlp_onnx.md`), atualizar `tests/validador_fichas_tecnicas.py` + `_test.py` e `README.md`.
- [x] 4.2 Criar CLIs com guarda Sentry (`scripts/treinar_consenso_secagem_v1.py`, `scripts/treinar_consenso_chuva_v1.py`) e publicar localmente (gitignored) os 3 artefatos GPU validados em `dados/modelos/consenso_v1/` validando smoke-test CPU real em modo completo e `WN3 = NaN`.
- [x] 4.3 Executar `openspec validate consenso-chuva-secagem-onnx-v1`, `pytest --cov=aresta_pipelines --cov=tests --cov-fail-under=100`, `ruff check src scripts tests`, abrir PR com DCO (`-s`), validar CI verde e aprovar/mergear via `/aprovar`.
