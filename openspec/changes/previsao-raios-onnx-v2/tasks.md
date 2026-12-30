# Plano de Tarefas — Refresh Previsão de Raios 7d v2 (`MLP Wide & Deep Multi-Head ONNX`)

## 1. Contrato de 96 Features Puras (`features_raios_7d.py`)
- [x] 1.1 (Red→Green) Atualizar `features_raios_7d_test.py` e `features_raios_7d.py` para o contrato v2 (`COLUNAS_FEATURES_RAIOS_7D_V2`, `96` features brutas dos `12` pilares canônicos + `ifs025` CAPE, `IDX_FONTES_RAIOS_V2`, `mascara_log1p_features_raios_v2`, `extrair_matriz_features_raios_v2` preservando `NaN`).

## 2. Grafo ONNX v2 com Âncoras Dinâmicas, Calibração Condicional e Invariantes (`modelo_mlp_onnx.py`)
- [x] 2.1 (Red→Green) Refatorar `modelo_mlp_onnx_test.py` e `modelo_mlp_onnx.py` sobre `nucleo_mlp_onnx.py`: `PesosMlpRaiosMultiHeadV2` (`Wide & Deep` + âncoras dinâmicas `CAPE` e `prec` + `Temperature Scaling` condicional a `IsNaN(wn3)` + monotonicidade de inclusão `p15 <= p25` e `p10 <= p25` no grafo ONNX + *Structured Model Dropout* + `prever_raios_operacional_onnx` com alerta Sentry).

## 3. Auditoria de Invariantes, Empacotamento v2, Documentação e Publicação Local
- [x] 3.1 (Red→Green) Atualizar `avaliacao_raios_5fold_test.py` e `avaliacao_raios_5fold.py` (`auditar_violacoes_inclusao_raios`, `exportar_pacote_modelo_raios_v2`).
- [x] 3.2 Criar `mlp_raios_multihead_7d_v2.md` (removendo `v1`), atualizar `scripts/treinar_previsao_raios_v2.py` (removendo `v1`), `tests/validador_fichas_tecnicas.py`, `arquitetura_mlp_multihead_onnx.md` e `README.md`.
- [x] 3.3 Publicar localmente (gitignored) o artefato GPU `mlp_raios_multihead_7d_v2.onnx` (`403,2 KB`) em `dados/modelos/previsao_raios_v2/`, rodar smoke-test CPU (`normal`, `WN3 = NaN`, `100% NaN`), validar `openspec`, `pytest` (`100%` cobertura), `ruff`, abrir PR #25 com DCO (`-s`) e aprovar/mergear via `/aprovar`.
