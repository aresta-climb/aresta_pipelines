# Spec Delta — Fichas Técnicas em Markdown por Dataset e Modelo

## Purpose

Garante documentação clara, padronizada e legível por humanos em português brasileiro para cada dataset observacional e modelo estatístico/ML construído pelo repositório.

## ADDED Requirements

### Requirement: Ficha Técnica obrigatória por dataset e modelo derivado
O sistema SHALL manter um arquivo Markdown em `docs/fichas_tecnicas/<identificador>.md` para cada um dos datasets e modelos do Golden Set (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`, `inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`, `combinado_areal_0p10_v1`, `combinado_hibrido_v1`, `raios_glm_horario_v1`, além dos perfis `xgboost_hurdle_causal_v1` e `mlp_residual_onnx_v1`).

#### Scenario: Estrutura mínima legível por humanos validada em teste
- **WHEN** a suíte de testes de documentação audita `docs/fichas_tecnicas/`
- **THEN** cada ficha SHALL existir em português brasileiro, sem ASCII art, contendo seções explícitas de Objetivo, Fontes de Entrada, Regras de Limpeza/Método, Métricas Validadas Out-of-Fold, Limitações Conhecidas e Comando de Reprodução
