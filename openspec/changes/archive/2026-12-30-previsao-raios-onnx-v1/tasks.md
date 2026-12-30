# Tarefas: Previsão Multi-Modelo de Raios até 7 Dias (`previsao-raios-onnx-v1`)

## 1. Engenharia de Features Multi-Modelo (`6–168 h` BRT)
- [x] 1.1 Escrever `src/aresta_pipelines/raios/features_raios_7d_test.py` (TDD Red) validando as `106` colunas canônicas, enriquecimento `NaN`-safe com fontes ausentes, flag `eh_coluna_log1p` e mapeamento de turnos BRT (`00–06`, `06–12`, `12–18`, `18–24`).
- [x] 1.2 Implementar `src/aresta_pipelines/raios/features_raios_7d.py` e atingir `100%` de cobertura.

## 2. Arquitetura `MLP Residual Multi-Head ONNX` com Temperature Scaling
- [x] 2.1 Escrever `src/aresta_pipelines/raios/modelo_mlp_onnx_test.py` (TDD Red) validando pré-processamento sem vazamento, treino NumPy determinístico, *temperature scaling* por cabeça, exportação ONNX opset 17, tolerância a `NaN` e paridade `< 1e-4` entre NumPy e `onnxruntime` em mini-lotes.
- [x] 2.2 Implementar `src/aresta_pipelines/raios/modelo_mlp_onnx.py` e atingir `100%` de cobertura.

## 3. Classificador Calibrado de UX (4 Níveis) e Dia Inteiro `06h–18h BRT`
- [x] 3.1 Escrever `src/aresta_pipelines/raios/classificador_ux_raios_test.py` (TDD Red) validando os 4 níveis (`< 15%`, `15–40%`, `40–70%`, `>= 70%`), tempestade forte (`>= 50%`), confiança de horizonte (`D0–D2`, `D3–D5`, `D6–D7`), combinação diária `06h–18h BRT` e recomendação de *alpine start*.
- [x] 3.2 Implementar `src/aresta_pipelines/raios/classificador_ux_raios.py` e atingir `100%` de cobertura.

## 4. Avaliação Espacial 5-Fold, Exportação Completa e Ficha Técnica Co-Locada
- [x] 4.1 Escrever `src/aresta_pipelines/raios/avaliacao_raios_5fold_test.py` (TDD Red) validando splits espaciais `0,5°`, métricas probabilísticas (`AUC`, `PR-AUC`, `Brier`, `BSS`, `ECE`, `CSI*`), resumo empírico por faixa UX e geração de `manifesto.json` + cópia da `FICHA_TECNICA.md`.
- [x] 4.2 Implementar `src/aresta_pipelines/raios/avaliacao_raios_5fold.py` e atingir `100%` de cobertura.
- [x] 4.3 Criar `src/aresta_pipelines/raios/mlp_raios_multihead_7d_v1.md` e integrá-la ao guardião `tests/validador_fichas_tecnicas.py` + `_test.py`.

## 5. CLI com Guarda Sentry, Execução Real nos 4 Meses e Validação Final
- [x] 5.1 Implementar `scripts/treinar_previsao_raios_v1.py` (com `executar_com_guarda_sentry`) e atualizar `README.md`.
- [x] 5.2 Executar `scripts/treinar_previsao_raios_v1.py` sobre o dataset real `6–168 h` (`5,05M` de linhas) gerando `dados/modelos/previsao_raios_v1/mlp_raios_multihead_7d_v1.onnx` calibrado com *temperature scaling* e auditando paridade + `ECE` pós-calibração.
- [x] 5.3 Validar `openspec validate previsao-raios-onnx-v1 --strict`, rodar `pytest --cov=aresta_pipelines --cov=tests` (`100,00%`), `ruff check src scripts tests`, abrir PR com assinatura DCO (`-s`) e verificar CI verde.
