# previsao-raios-onnx Specification

## Purpose

Prevê probabilidades calibradas de tempestade elétrica para os próximos 7 dias (`6–168 h`) alinhadas aos turnos do escalador em horário de Brasília usando uma `MLP Residual Multi-Head ONNX` leve e tolerante a `NaN`, com contrato calibrado de UX.

## Requirements

### Requirement: Engenharia de Features Multi-Modelo NaN-Safe e Turnos BRT (`6–168 h`)
O módulo `features_raios_7d` MUST/DEVE padronizar as `106` features canônicas das `11` fontes em blocos de `6 h` alinhados em BRT (`AT TIME ZONE 'UTC'`), tratando fontes de horizonte curto (`UKMO`, `ARPEGE`, `CMA`) de forma `NaN`-safe.

#### Scenario: Enriquecimento determinístico com fontes parcialmente ausentes
- **WHEN** um bloco `6 h` em `lead = 135 h` não possui dados de `UKMO`, `ARPEGE` nem `CMA` (`NaN`)
- **THEN** todas as estatísticas derivadas multi-modelo (`conv_log_cape_*`, `nwp_prec_*`, `ens_prob_2mm_mean`) calculam sobre os modelos disponíveis sem propagar `NaN` indevido e preservam a ordem exata das `106` colunas de `COLUNAS_FEATURES_RAIOS_7D`

#### Scenario: Identificação dos turnos BRT a partir de timestamp UTC
- **WHEN** é fornecido um instante de início de bloco em UTC (`03`, `09`, `15` ou `21` UTC)
- **THEN** o mapeador retorna respectivamente `madrugada_00_06`, `manha_06_12`, `tarde_12_18` ou `noite_18_24` e lança `ValueError` para horas desalinhadas da grade `6 h` BRT

### Requirement: Exportação ONNX Opset 17 Multi-Head com Máscara NaN e Temperature Scaling
O módulo `modelo_mlp_onnx` MUST/DEVE implementar a `MLP Residual Multi-Head` com máscara `NaN`, *Temperature Scaling* por cabeça e exportação direta ONNX opset 17 (sem `PyTorch`), garantindo paridade `< 1e-4` em `onnxruntime`.

#### Scenario: Inferência ONNX CPU tolerante a NaN e paridade com NumPy
- **WHEN** o modelo exportado `.onnx` é executado em `onnxruntime` CPU sobre um lote contendo valores `NaN` em mini-lotes
- **THEN** as probabilidades retornadas têm formato `(N, 3)` no intervalo `[0, 1]`, sem `NaN`, e erro máximo absoluto `< 1e-4` em relação ao forward de referência em NumPy

#### Scenario: Calibração por temperatura reduzindo erro de calibração
- **WHEN** `ajustar_temperatura_logits` recebe logits superconfiantes e rótulos binários de validação
- **THEN** encontra um escalar `T > 0` que reduz a *log-loss* de validação preservando a ordenação (`AUC-ROC`)

### Requirement: Classificação Calibrada de UX (4 Níveis) e Combinação Diária `06h–18h BRT`
O módulo `classificador_ux_raios` MUST/DEVE mapear probabilidades calibradas para 4 níveis humanos, bandeira de tempestade forte, confiança por horizonte (`D0–D7`) e combinação diária `06h–18h BRT` com sinal de *alpine start*.

#### Scenario: Detecção de janela de alpine start e tempestade forte à tarde
- **WHEN** um pico apresenta `p_manha = 0,04` (`baixo`) e `p_tarde = 0,84` com `p_forte_tarde = 0,76` em `D-1` (`lead = 27 h`)
- **THEN** a tarde recebe nível `muito_alto`, `tempestade_forte_provavel = True`, confiança `firme`, o dia inteiro `06h–18h` indica `alpine_start_recomendado = True` e as mensagens jamais afirmam "zero risco"

### Requirement: Validação Espacial 5-Fold, Ficha Técnica Co-Locada e Guarda Sentry
O módulo `avaliacao_raios_5fold` MUST/DEVE computar métricas OOF (`AUC`, `PR-AUC`, `Brier`, `BSS`, `ECE`, `CSI*`), auditar faixas UX, gerar `manifesto.json` + cópia da Ficha Técnica co-locada validada no CI e proteger a CLI com Sentry.

#### Scenario: Auditoria CI das Fichas Técnicas incluindo o modelo da Fase 3
- **WHEN** a suíte de testes de governança (`tests/validador_fichas_tecnicas_test.py`) é executada no CI
- **THEN** valida todas as `10` fichas do Golden Set v1 e `src/aresta_pipelines/raios/mlp_raios_multihead_7d_v1.md`, verificando todas as seções obrigatórias e ausência absoluta de ASCII art
