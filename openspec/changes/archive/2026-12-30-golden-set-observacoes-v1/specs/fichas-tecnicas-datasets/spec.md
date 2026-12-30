# Spec Delta — Fichas Técnicas em Markdown por Dataset e Modelo

## Purpose

Garante documentação clara, padronizada e legível por humanos em português brasileiro para cada dataset observacional e modelo estatístico/ML construído pelo repositório.

## ADDED Requirements

### Requirement: Ficha Técnica obrigatória co-locada por dataset e modelo derivado
O sistema SHALL manter uma ficha técnica em Markdown co-locada em `src/aresta_pipelines/observacoes/<identificador>.md` para cada dataset e modelo do Golden Set, e SHALL copiá-la para a pasta de saída correspondente em `dados/` durante a execução do pipeline.

#### Scenario: Presença das fichas obrigatórias co-locadas e estrutura legível por humanos
- **WHEN** a suíte de testes audita `src/aresta_pipelines/observacoes/` para os 10 identificadores (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`, `inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`, `combinado_areal_0p10_v1`, `combinado_hibrido_v1`, `raios_glm_horario_v1`, `xgboost_hurdle_causal_v1` e `mlp_residual_onnx_v1`)
- **THEN** cada ficha SHALL existir em português brasileiro, sem ASCII art, contendo seções explícitas de Objetivo, Fontes de Entrada, Regras de Limpeza/Método, Métricas Validadas Out-of-Fold, Limitações Conhecidas e Comando de Reprodução
