# fichas-tecnicas-datasets Specification

## Purpose

Garante documentação clara, padronizada e legível por humanos em português brasileiro para cada dataset observacional, guia arquitetural e modelo estatístico/ML construído pelo repositório.

## Requirements

### Requirement: Ficha Técnica obrigatória co-locada por dataset e modelo derivado
O sistema SHALL manter fichas técnicas co-locadas em `observacoes/`, `raios/`, `consenso/` (`consenso_secagem_v1_mlp_onnx.md`, `consenso_chuva_6h_v1_mlp_onnx.md`, `consenso_chuva_24h_v1_mlp_onnx.md`) e o guia arquitetural `modelos_onnx/arquitetura_mlp_multihead_onnx.md`, replicando-as junto aos modelos versionados em `modelos/` (auditados em CI) e às saídas locais em `dados/`.

#### Scenario: Presença das fichas obrigatórias co-locadas e estrutura legível por humanos
- **WHEN** a suíte de testes audita `observacoes/`, `raios/`, `consenso/` e `modelos_onnx/`
- **THEN** todas as fichas obrigatórias do Golden Set v2, raios, consenso de chuva/secagem e o guia `arquitetura_mlp_multihead_onnx.md` SHALL existir em português brasileiro, sem ASCII art e com todas as seções mínimas válidas
