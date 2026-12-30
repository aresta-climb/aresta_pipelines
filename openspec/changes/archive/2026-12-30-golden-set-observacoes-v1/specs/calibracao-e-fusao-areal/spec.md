# Spec Delta — Calibração Individual, Fusão Areal 5-Fold e Combinado Híbrido

## Purpose

Produz os produtos areais calibrados individuais (`inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`), a fusão multi-fonte `combinado_areal_0p10_v1` treinada em validação cruzada espacial 5-Fold sem vazamento, e a estimativa pontual `combinado_hibrido_v1` com probabilidades calibradas de chuva.

## ADDED Requirements

### Requirement: Preservação das séries puras e máscara explícita de lacunas
O sistema SHALL manter `google_pardig`, `nasa_imerg_late` e `inpe_merge` puros intactos e expor uma máscara explícita dos quadros ausentes (ex.: lacunas HTTP 404 do PARDIG) para impedir que falhas de coleta sejam confundidas com `0,0 mm`.

#### Scenario: Quadro ausente do PARDIG-NRT
- **WHEN** um quadro de 15 minutos do PARDIG-NRT está marcado como ausente no manifesto de coleta
- **THEN** a agregação horária/6h/24h SHALL sinalizar a lacuna na coluna de integridade em vez de imputar `0,0 mm` silenciosamente

### Requirement: Calibração individual por Quantile Mapping regional
O sistema SHALL gerar `inpe_merge_calibrado_v1` e `pardig_nrt_calibrado_v1` usando `Quantile Mapping` regional preservador de zeros (`0 → 0`), ajustado estritamente fora da amostra via 5-Fold por blocos espaciais de `0,5° × 0,5°`.

#### Scenario: Correção do viés regional do INPE MERGE preservando dias secos
- **WHEN** `inpe_merge_calibrado_v1` é gerado em validação cruzada 5-Fold sobre `combinado_pontual_v1`
- **THEN** o viés multiplicativo regional (de `-43%` no Norte a `-15%` no Sul) SHALL convergir para a faixa `[0,95×; 1,05×]` mantendo `0,0 mm` mapeado em `0,0 mm`

### Requirement: Fusão areal causal 5-Fold em combinado_areal_0p10_v1
O sistema SHALL construir `combinado_areal_0p10_v1` nas escalas `1 h`, `6 h` e `24 h` com particionamento `GroupKFold(5)` por blocos espaciais `0,5° × 0,5°` (~55 km) usando `XGBoost Two-Stage Hurdle Causal (t-1, t)` sobre `INPE MERGE + PARDIG-NRT + GOES-19 GLM`, fornecendo um fallback `Satélite Puro Causal (PARDIG + IMERG + GLM)` quando `INPE MERGE` estiver indisponível e um exportador opcional para `MLP Residual ONNX` em CPU.

#### Scenario: Predições históricas estritamente fora da amostra e probabilidades calibradas
- **WHEN** `combinado_areal_0p10_v1` é materializado para avaliação de modelos de previsão
- **THEN** cada observação SHALL conter a lâmina estimada `chuva_mm` e as probabilidades calibradas `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm` obtidas estritamente no fold onde o bloco espacial de `0,5°` ficou oculto no treino

#### Scenario: Acionamento do fallback Satélite Puro com observabilidade
- **WHEN** o produto `INPE MERGE` está indisponível para um intervalo em execução operacional
- **THEN** o sistema SHALL acionar o modelo `Satélite Puro Causal`, registrar o modo de contingência na coluna `modo_fusao` e reportar o acionamento ao Sentry

### Requirement: Refinamento pontual em combinado_hibrido_v1
O sistema SHALL gerar `combinado_hibrido_v1` separadamente sobre `combinado_areal_0p10_v1` e `combinado_pontual_v1` utilizando `Residual Kriging / IDW` com decaimento exponencial (`L ≈ 5,5 km`, efeito pepita `53%`), garantindo avaliação estritamente *leave-station-out* nas estações e estimativa sem degradação para os 32 picos públicos com `chuva_mm`, `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm`.

#### Scenario: Pico sem pluviômetro próximo (distância superior a 10 km)
- **WHEN** o pluviômetro limpo mais próximo ao pico está a mais de `10 km` de distância
- **THEN** o peso residual do `combinado_hibrido_v1` SHALL encolher suavemente até convergir para `combinado_areal_0p10_v1` sem degradar o erro absoluto médio
