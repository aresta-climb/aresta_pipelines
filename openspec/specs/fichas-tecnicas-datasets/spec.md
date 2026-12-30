# fichas-tecnicas-datasets Specification

## Purpose

Garante documentação clara, padronizada e legível por humanos em português brasileiro para cada dataset observacional, guia arquitetural e modelo estatístico/ML construído pelo repositório.

## Requirements

### Requirement: Ficha Técnica obrigatória co-locada por dataset e modelo derivado
O sistema SHALL manter fichas técnicas co-locadas em `src/aresta_pipelines/observacoes/<id>.md` para os `9` identificadores ativos do Golden Set v2 e o guia arquitetural `src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md`, copiando automaticamente as fichas relevantes para as pastas de saída em `dados/`.

#### Scenario: Presença das fichas obrigatórias co-locadas e estrutura legível por humanos
- **WHEN** a suíte de testes audita `observacoes/`, `raios/` e `modelos_onnx/` para os `9` identificadores do Golden Set v2 (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`, `inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`, `combinado_areal_0p10_v2`, `combinado_hibrido_v2`, `raios_glm_horario_v1`, `mlp_residual_onnx_v2`), a ficha de raios e o guia `arquitetura_mlp_multihead_onnx.md`
- **THEN** cada documento SHALL existir em português brasileiro, sem ASCII art, contendo seções explícitas de Objetivo, Fontes de Entrada, Regras de Limpeza/Método, Métricas Validadas Out-of-Fold, Limitações Conhecidas e Comando de Reprodução (ou seções arquiteturais equivalentes no guia)
