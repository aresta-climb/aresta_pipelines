# Spec Delta — Calibração Individual, Fusão Areal v2 (`MLP ONNX`) e Combinado Híbrido v2

## Purpose

Evolui a camada de fusão areal e o combinado híbrido do Golden Set Observacional para a versão v2 unificada em `MLP Residual Multi-Head ONNX`, eliminando `XGBoost Hurdle` do runtime operacional e corrigindo lacunas de `GOES-19 GLM` e lags contíguos.

## REMOVED Requirements

### Requirement: Fusão areal causal 5-Fold em combinado_areal_0p10_v1
**Reason**: Substituído em corte limpo pela arquitetura unificada `MLP Residual Multi-Head ONNX v2` (`combinado_areal_0p10_v2`), que vence o `XGBoost Hurdle v1` nas 5 macro-regiões, absorve quedas de `INPE MERGE` e `PARDIG-NRT` no mesmo arquivo `.onnx` (`10,8×` menor) e remove `xgboost` do runtime operacional.
**Migration**: Utilizar `combinado_areal_0p10_v2` e `combinado_areal_v2_mlp_onnx.onnx` (Fase 4A).

## ADDED Requirements

### Requirement: Fusão areal unificada v2 em combinado_areal_0p10_v2 via MLP Multi-Head ONNX
O sistema SHALL construir `combinado_areal_0p10_v2` em `6 h` e `24 h` com um único artefato `MLP Residual Multi-Head ONNX` (`opset 17`, sem `XGBoost` nem `PyTorch` em produção) recebendo `18` entradas causais puras (sem `sin_doy/cos_doy`), com máscara `IsNaN`, *Temperature Scaling* e fator de Jensen condicionais a `IsNaN(merge_mm)` e restrições físicas (`chuva_mm >= 0`, `0 <= p10 <= p2 <= p02 <= 1`) embutidas no grafo.

#### Scenario: Predições históricas fora da amostra e invariantes no grafo ONNX
- **WHEN** `combinado_areal_0p10_v2` é materializado via validação cruzada 5-Fold (Espaço-Temporal `±2 d` para auditoria e Espacial `0,5°` para OOF completo)
- **THEN** cada observação SHALL conter `chuva_mm`, `prob_chuva_0p2mm`, `prob_chuva_2mm`, `prob_chuva_10mm` e `modo_fusao = "mlp_residual_onnx_v2"` satisfazendo `0 <= p10 <= p2 <= p02 <= 1`, `chuva_mm >= 0` e zero valores `NaN`/`Inf`

#### Scenario: Resiliência nativa a queda de INPE MERGE ou PARDIG-NRT no mesmo arquivo `.onnx`
- **WHEN** `INPE MERGE` está indisponível (`merge_mm = NaN` e `merge_lag1_mm = NaN`) ou `PARDIG-NRT` apresenta lacuna HTTP 404 (`pardig_mm = NaN`) em inferência operacional
- **THEN** o mesmo arquivo `combinado_areal_v2_mlp_onnx.onnx` SHALL processar o lote via `onnxruntime` CPU sem trocar de modelo, registrando `modo_fusao = "mlp_onnx_v2_sem_merge"` quando `INPE MERGE` estiver ausente e reportando o aviso ao Sentry

### Requirement: Alinhamento íntegro de `GOES-19 GLM` em todas as estações públicas e lags contíguos `t - 6 h`
O orquestrador do Golden Set v2 SHALL calcular `GOES-19 GLM` geodésico (`<= 25 km`) para todos os alvos públicos (`INMET`, `CEMADEN` e `32` picos, zero `residencia_camera`), preservar `NaN` autêntico em blocos `6 h` incompletos e calcular lags `t - 6 h` sobre a grade temporal contígua antes do join com as estações.

#### Scenario: Estação com lacuna de vários dias não recebe lag de data antiga
- **WHEN** uma estação válida registra leituras no dia `D` e volta a operar apenas no dia `D + 3`
- **THEN** as colunas `*_lag1_*` no primeiro bloco do dia `D + 3` SHALL refletir exatamente o bloco `t - 6 h` da grade satelital contígua (ou `NaN` se o satélite esteve incompleto), nunca o bloco do dia `D`

## MODIFIED Requirements

### Requirement: Refinamento pontual em combinado_hibrido_v1
O sistema SHALL gerar `combinado_hibrido_v2` separadamente sobre `combinado_areal_0p10_v2` e `combinado_pontual_v1` utilizando `Residual Kriging / IDW` (`L = 5,5 km`, efeito pepita `53%`), garantindo avaliação *leave-station-out* nas estações públicas e estimativa para os `32` picos públicos com `chuva_mm`, `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm`.

#### Scenario: Pico sem pluviômetro próximo (distância superior a 10 km)
- **WHEN** o pluviômetro limpo mais próximo ao pico está a mais de `10 km` de distância
- **THEN** o peso residual do `combinado_hibrido_v2` SHALL encolher suavemente até convergir para `combinado_areal_0p10_v2` sem degradar o erro absoluto médio
