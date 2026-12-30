# Spec Delta — Previsão Multi-Modelo de Raios 7d v2 (`previsao-raios-onnx-v2`)

## Purpose

Evolui a previsão de raios 7d (`6–168 h` BRT) para o contrato puro `v2` de `96` entradas brutas alinhadas aos `12` pilares canônicos, com resiliência nativa a `WeatherNext 3 = NaN` e invariantes físicos de inclusão de conjuntos no grafo ONNX `opset 17`.

## MODIFIED Requirements

### Requirement: Engenharia de Features Multi-Modelo NaN-Safe e Turnos BRT (`6–168 h`)
O módulo `features_raios_7d` SHALL padronizar o contrato puro de `96` features brutas (`12` pilares canônicos + `ifs025` CAPE, sem `ARPEGE`, `CMA`, `sin_doy/cos_doy` ou pré-agregações externas) preservando `NaN` autêntico em blocos de `6 h` alinhados em BRT (`AT TIME ZONE 'UTC'`).

#### Scenario: Enriquecimento determinístico com fontes parcialmente ausentes
- **WHEN** `extrair_matriz_features_raios_v2` recebe um bloco `6 h` com `UKMO`, `AICON` ou `WeatherNext 3` nulos (`NaN`)
- **THEN** SHALL preservar `NaN` nativo em `float32` na ordem exata das `96` colunas de `COLUNAS_FEATURES_RAIOS_7D_V2` e lançar `ValueError` fail-fast se faltar alguma coluna obrigatória

#### Scenario: Identificação dos turnos BRT a partir de timestamp UTC
- **WHEN** é fornecido um instante de início de bloco em UTC (`03`, `09`, `15` ou `21` UTC)
- **THEN** o mapeador retorna respectivamente `madrugada_00_06`, `manha_06_12`, `tarde_12_18` ou `noite_18_24` e lança `ValueError` para horas desalinhadas da grade `6 h` BRT

### Requirement: Exportação ONNX Opset 17 Multi-Head com Máscara NaN e Temperature Scaling
O módulo `modelo_mlp_onnx` SHALL construir e inferir em CPU (`onnxruntime`, zero `PyTorch`) a `MLP Wide & Deep Residual Multi-Head ONNX v2` (`features [batch, 96]` → `probs_3alvos [batch, 3]`) com âncoras dinâmicas no grafo, *Temperature Scaling* condicional a `IsNaN(wn3_chuva_sum)` e invariantes estruturais `0 <= p_15_n2 <= p_25_n2 <= 1` e `0 <= p_25_n10 <= p_25_n2 <= 1`, reportando ao Sentry quando `WeatherNext 3` estiver ausente.

#### Scenario: Inferência ONNX CPU tolerante a NaN e paridade com NumPy
- **WHEN** o modelo exportado `.onnx` executa em `onnxruntime` CPU sobre lotes normais, com `WN3 = NaN` ou `100% NaN`
- **THEN** as probabilidades retornadas têm formato `(N, 3)` em `[0, 1]`, sem `NaN`, satisfazem `p_15_n2 <= p_25_n2` e `p_25_n10 <= p_25_n2` com `0` violações físicas e erro máximo `< 1e-4` vs NumPy

#### Scenario: Calibração por temperatura reduzindo erro de calibração
- **WHEN** `ajustar_temperatura_logits` recebe logits superconfiantes e rótulos binários de validação
- **THEN** encontra um escalar `T > 0` que reduz a *log-loss* de validação preservando a ordenação (`AUC-ROC`)

### Requirement: Validação Espacial 5-Fold, Ficha Técnica Co-Locada e Guarda Sentry
O módulo `avaliacao_raios_5fold` SHALL computar métricas OOF (`AUC`, `PR-AUC`, `Brier`, `BSS`, `ECE`, `CSI*`), auditar zero violações físicas de inclusão (`auditar_violacoes_inclusao_raios`), exportar o pacote `mlp_raios_multihead_7d_v2` com Ficha Técnica e guia arquitetural ONNX validados em CI e proteger a CLI com Sentry.

#### Scenario: Auditoria CI das Fichas Técnicas incluindo o modelo da Fase 3
- **WHEN** a suíte de testes de governança (`tests/validador_fichas_tecnicas_test.py`) é executada no CI
- **THEN** valida todas as fichas obrigatórias do Golden Set v2, do Consenso 7d, de `src/aresta_pipelines/raios/mlp_raios_multihead_7d_v2.md` e do guia `arquitetura_mlp_multihead_onnx.md` sem ASCII art
