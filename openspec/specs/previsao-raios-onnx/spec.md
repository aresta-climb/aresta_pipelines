# previsao-raios-onnx Specification

## Purpose

Prevê probabilidades calibradas de tempestade elétrica para os próximos 7 dias (`6–168 h`) alinhadas aos turnos do escalador em horário de Brasília usando uma `MLP Residual Multi-Head ONNX` leve e tolerante a `NaN`, com contrato calibrado de UX.

## Requirements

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

### Requirement: Classificação Calibrada de UX (4 Níveis) e Combinação Diária `06h–18h BRT`
O módulo `classificador_ux_raios` MUST/DEVE mapear probabilidades calibradas para 4 níveis humanos, bandeira de tempestade forte, confiança por horizonte (`D0–D7`) e combinação diária `06h–18h BRT` com sinal de *alpine start*.

#### Scenario: Detecção de janela de alpine start e tempestade forte à tarde
- **WHEN** um pico apresenta `p_manha = 0,04` (`baixo`) e `p_tarde = 0,84` com `p_forte_tarde = 0,76` em `D-1` (`lead = 27 h`)
- **THEN** a tarde recebe nível `muito_alto`, `tempestade_forte_provavel = True`, confiança `firme`, o dia inteiro `06h–18h` indica `alpine_start_recomendado = True` e as mensagens jamais afirmam "zero risco"

### Requirement: Validação Espacial 5-Fold, Ficha Técnica Co-Locada e Guarda Sentry
O módulo `avaliacao_raios_5fold` SHALL computar métricas OOF (`AUC`, `PR-AUC`, `Brier`, `BSS`, `ECE`, `CSI*`), auditar zero violações físicas de inclusão (`auditar_violacoes_inclusao_raios`), exportar o pacote `mlp_raios_multihead_7d_v2` com Ficha Técnica e guia arquitetural ONNX validados em CI e proteger a CLI com Sentry.

#### Scenario: Auditoria CI das Fichas Técnicas incluindo o modelo da Fase 3
- **WHEN** a suíte de testes de governança (`tests/validador_fichas_tecnicas_test.py`) é executada no CI
- **THEN** valida todas as fichas obrigatórias do Golden Set v2, do Consenso 7d, de `src/aresta_pipelines/raios/mlp_raios_multihead_7d_v2.md` e do guia `arquitetura_mlp_multihead_onnx.md` sem ASCII art
