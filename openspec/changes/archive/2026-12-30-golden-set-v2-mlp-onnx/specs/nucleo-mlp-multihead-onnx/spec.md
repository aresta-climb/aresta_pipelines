# Spec Delta — Núcleo Compartilhado `MLP Multi-Head ONNX` e Validação Espaço-Temporal

## Purpose

Fornece os blocos determinísticos e independentes de `PyTorch` para construir, calibrar, auditar e inferir modelos da família unificada `MLP Multi-Head ONNX` (`opset 17`, `ir_version = 9`) com resiliência nativa a `NaN` e validação cruzada 5-Fold Espaço-Temporal estrita (`±2 dias` de embargo).

## ADDED Requirements

### Requirement: Primitivas determinísticas de grafo ONNX opset 17 com máscara `IsNaN` e âncoras dinâmicas
O módulo `aresta_pipelines.modelos_onnx.nucleo_mlp_onnx` SHALL construir nós ONNX opset 17 (`ir_version = 9`) sem dependência de `PyTorch` para pré-processamento com máscara explícita `IsNaN`, âncoras dinâmicas ponderadas por precisão re-normalizadas sobre entradas não-`NaN`, camadas `Linear + LayerNormalization + SiLU` e blocos residuais, validando integralmente cada artefato com `onnx.checker.check_model` antes da escrita atômica.

#### Scenario: Âncora dinâmica ONNX re-normaliza automaticamente quando fontes estão `NaN`
- **WHEN** um grafo construído com `adicionar_ancora_dinamica_onnx` recebe um lote contendo `NaN` em um subconjunto de modelos (ex.: queda total do `WeatherNext 3`)
- **THEN** a âncora dinâmica SHALL ignorar exclusivamente os canais `NaN`, re-normalizar os pesos aprendidos sobre os modelos vivos sem produzir `NaN`/`Inf` e convergir para o fallback de segurança quando 100% dos modelos forem `NaN`

#### Scenario: Auditoria automatizada de paridade e presença do operador `IsNaN`
- **WHEN** `auditar_artefato_onnx` avalia um arquivo `.onnx` exportado em `onnxruntime` CPU single-thread contra o forward de referência em NumPy
- **THEN** SHALL confirmar `onnx.checker` aprovado, presença do operador `IsNaN` no grafo, erro máximo absoluto dentro da tolerância (`< 1e-4`) e zero saídas não finitas

### Requirement: Particionamento 5-Fold Espaço-Temporal Estrito com Embargo
O módulo `nucleo_mlp_onnx` SHALL oferecer `atribuir_folds_espaco_temporais` particionando simultaneamente em `K` blocos espaciais (`0,5° × 0,5°`) e `K` janelas temporais contíguas, retornando para cada fold `k` as máscaras disjuntas `(treino, validacao)` com embargo configurável (padrão `±2 dias`) impedindo vazamento sinótico e espacial.

#### Scenario: Isolamento simultâneo de espaço e janela de embargo temporal
- **WHEN** `gerar_splits_espaco_temporais` produz os pares `(treino, validacao)` para `K = 5` e `embargo_dias = 2`
- **THEN** nenhuma amostra de treino SHALL pertencer ao mesmo bloco espacial `0,5°` da validação nem cair dentro da janela `[t_val_min - 2 d, t_val_max + 2 d]`

### Requirement: Documentação arquitetural unificada co-locada da família `MLP Multi-Head ONNX`
O repositório SHALL manter o guia arquitetural legível por humanos em português brasileiro (sem ASCII art, com diagramas Mermaid e tabelas Markdown) em `src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md` documentando o padrão arquitetural unificado dos modelos ONNX, o contrato de resiliência a `NaN`, os invariantes físicos embutidos e a política de validação e retreinamento.

#### Scenario: Validação automática em CI da documentação arquitetural
- **WHEN** a suíte de testes de governança executa no CI
- **THEN** `src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md` SHALL existir sem ASCII art e contendo todas as seções mínimas de documentação técnica
