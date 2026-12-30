# Spec Delta — Consenso Unificado de Chuva 7d e Secagem 7d (`MLP Wide & Deep ONNX v1`)

## Purpose

Padroniza o catálogo dos `12` pilares meteorológicos canônicos e implementa a exportação ONNX opset 17 e inferência CPU unificada dos modelos de consenso 7d de secagem (`T, Td, UR, Vento, Rad 3h, VPD`) e chuva (`6 h` e `24 h BRT`), com resiliência nativa a `WeatherNext 3 = NaN` e invariantes físicos no grafo.

## ADDED Requirements

### Requirement: Catálogo dos 12 pilares canônicos e física termodinâmica de secagem
O módulo `aresta_pipelines.consenso.pilares_canonicos` SHALL definir os `12` pilares meteorológicos aprovados, excluir os `4` modelos descartados (`jma`, `cma`, `arpege`, `cmc_gem`), validar os contratos de features preservando `NaN` (`86` Secagem, `107` Chuva `6 h`, `86` Chuva `24 h`) e calcular `UR`, `VPD` (Magnus-Tetens) e radiação astronômica `TOA 3 h`.

#### Scenario: Falha explícita quando coluna obrigatória do contrato está ausente
- **WHEN** `extrair_matriz_features_por_contrato` recebe um DataFrame sem uma das colunas exigidas pelo contrato ONNX
- **THEN** SHALL lançar `ValueError` fail-fast nomeando as colunas ausentes em vez de preencher silenciosamente com zeros

#### Scenario: Consistência termodinâmica de UR e VPD via Magnus
- **WHEN** `calcular_ur_e_vpd_magnus` recebe temperatura `T` e ponto de orvalho `Td <= T`
- **THEN** SHALL retornar `0 <= UR <= 100%` (`UR = 100%` e `VPD = 0 kPa` quando `Td == T`) e `VPD >= 0 kPa`

### Requirement: Consenso de Secagem 7d v1 em ONNX opset 17 com invariantes físicos e resiliência `WN3 = NaN`
O módulo `aresta_pipelines.consenso.consenso_secagem_onnx` SHALL construir e inferir em CPU (`onnxruntime`, zero `PyTorch`) o grafo `MLP Wide & Deep Multi-Head ONNX` (`features [batch, 86]` → `secagem_t_td_w_rad [batch, 4]`) com âncoras dinâmicas ponderadas por precisão re-normalizadas sobre `~IsNaN`, ramo linear *Wide* sem clipping e invariantes físicos estruturais (`Td <= T`, `W >= 0`, `0 <= Rad <= TOA`) dentro do grafo ONNX.

#### Scenario: Inferência de secagem preserva invariantes físicos mesmo sob queda total de `WeatherNext 3` ou `100% NaN`
- **WHEN** `prever_consenso_secagem_onnx` recebe lotes normais, lotes com `WeatherNext 3 = NaN` ou linhas com `100%` dos modelos em `NaN`
- **THEN** SHALL produzir saídas finitas satisfazendo `ponto_orvalho_c <= temp_c`, `vento_ms >= 0`, `0 <= radiacao_3h_wm2 <= rad_toa_3h`, `0 <= umidade_rel_pct <= 100` e `vpd_kpa >= 0`, registrando `modo_consenso = "mlp_onnx_v1_sem_wn3"` e alertando o Sentry quando `WN3` estiver ausente

### Requirement: Consenso de Chuva 7d v1 (`6 h` e `24 h BRT`) em ONNX opset 17 com calibração condicional a `WN3`
O módulo `aresta_pipelines.consenso.consenso_chuva_onnx` SHALL construir e inferir em CPU (`onnxruntime`, zero `PyTorch`) os grafos `6 h BRT` (`107` cols) e `24 h BRT` (`86` cols) retornando `previsoes_4cabecas [batch, 4]`, com âncora dinâmica de chuva, *Temperature Scaling* e Jensen condicionais a `IsNaN(wn3_imerg)` e monotonicidade estrutural no grafo ONNX.

#### Scenario: Resiliência operacional a `WeatherNext 3 = NaN` no mesmo arquivo `.onnx` com alerta Sentry
- **WHEN** `prever_consenso_chuva_onnx` executa em escala `6 h` ou `24 h` com `wn3_imerg = NaN`
- **THEN** SHALL retornar probabilidades monotônicas calibradas e `chuva_mm >= 0` sem trocar de artefato, registrar `modo_consenso = "mlp_onnx_v1_sem_wn3"` e enviar alerta `warning` ao Sentry
