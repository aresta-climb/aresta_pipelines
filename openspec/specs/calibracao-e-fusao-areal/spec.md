# calibracao-e-fusao-areal Specification

## Purpose

Produz os produtos areais calibrados individuais (`inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`), a fusão multi-fonte unificada `combinado_areal_0p10_v2` via `MLP Residual Multi-Head ONNX` sem vazamento, e a estimativa pontual `combinado_hibrido_v2` com probabilidades calibradas de chuva.

## Requirements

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

### Requirement: Refinamento pontual em combinado_hibrido_v1
O sistema SHALL gerar `combinado_hibrido_v2` separadamente sobre `combinado_areal_0p10_v2` e `combinado_pontual_v1` utilizando `Residual Kriging / IDW` (`L = 5,5 km`, efeito pepita `53%`), garantindo avaliação *leave-station-out* nas estações públicas e estimativa para os `32` picos públicos com `chuva_mm`, `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm`.

#### Scenario: Pico sem pluviômetro próximo (distância superior a 10 km)
- **WHEN** o pluviômetro limpo mais próximo ao pico está a mais de `10 km` de distância
- **THEN** o peso residual do `combinado_hibrido_v2` SHALL encolher suavemente até convergir para `combinado_areal_0p10_v2` sem degradar o erro absoluto médio
