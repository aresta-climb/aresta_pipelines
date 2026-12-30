# Spec Delta — Fichas Técnicas dos Modelos de Consenso 7d (`Chuva` e `Secagem`)

## Purpose

Garante que as 3 Fichas Técnicas humanas co-locadas dos modelos de consenso 7d (`Secagem`, `Chuva 6 h` e `Chuva 24 h`) sejam validadas automaticamente em CI sem ASCII art.

## MODIFIED Requirements

### Requirement: Ficha Técnica obrigatória co-locada por dataset e modelo derivado
O sistema SHALL manter fichas técnicas co-locadas em `observacoes/`, `raios/`, `consenso/` (`consenso_secagem_v1_mlp_onnx.md`, `consenso_chuva_6h_v1_mlp_onnx.md`, `consenso_chuva_24h_v1_mlp_onnx.md`) e o guia arquitetural `modelos_onnx/arquitetura_mlp_multihead_onnx.md`, copiando automaticamente as fichas para as pastas de saída em `dados/`.

#### Scenario: Presença das fichas obrigatórias co-locadas e estrutura legível por humanos
- **WHEN** a suíte de testes audita `observacoes/`, `raios/`, `consenso/` e `modelos_onnx/`
- **THEN** todas as fichas obrigatórias do Golden Set v2, raios, consenso de chuva/secagem e o guia `arquitetura_mlp_multihead_onnx.md` SHALL existir em português brasileiro, sem ASCII art e com todas as seções mínimas válidas
