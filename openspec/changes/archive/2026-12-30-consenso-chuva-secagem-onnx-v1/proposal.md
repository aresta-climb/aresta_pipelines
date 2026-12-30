# Proposta — Consenso Unificado de Chuva 7d (`6 h` e `24 h`) e Secagem 7d (`MLP Wide & Deep Multi-Head ONNX v1`)

## Por quê (Problema e Evidência Científica)

O consenso atual do Aresta Climb combina apenas `6` NWPs determinísticos por média simples com lapse-rate estático `-6,5 °C/km`, apresentando `BSS ≥ 2 mm = 0,1673` em `6 h` (`0,1789` em `D-1 19h BRT` nos `32` picos) e erro de secagem elevado (`VPD = 0,307 kPa`, vento `1,106 m/s`).

Após corrigirmos os 3 bugs forenses de dados (`PR #22`) e retreinarmos os modelos sobre os **12 pilares canônicos** (descartando os `4` modelos fracos `jma_gsm`, `cma_grapes_global`, `meteofrance_arpege_world025` e `cmc_gem_gdps_15km`) em **Validação Cruzada 5-Fold Espaço-Temporal Estrita (`embargo ±2 dias`)**:
1. **Consenso de Secagem 7d (`consenso_secagem_v1_mlp_onnx.onnx`, `220,5 KB`):** vence `LightGBM`, `XGBoost`, `Ridge` e `WeatherNext 3` em **6/6 métricas** (`T = 1,135 °C`, `Td = 1,135 °C`, `UR = 6,39 pp`, `Vento = 0,912 m/s`, `Rad 3h = 93,9 W/m²`, `VPD = 0,2629 kPa`), corta em **`-24,7%`** o erro térmico em alta montanha (`|Δz| ≥ 400 m`) via ramo linear *Wide* sem clipping e, sob **queda total de `WeatherNext 3` (`WN3 = NaN`)**, vence o `LightGBM SEM WN3` dedicado e o próprio `WeatherNext 3` isolado usando o **mesmo `.onnx`**.
2. **Consenso de Chuva 7d `6 h` e `24 h` (`consenso_chuva_6h_v1_mlp_onnx.onnx`, `313,2 KB`; `consenso_chuva_24h_v1_mlp_onnx.onnx`, `295,3 KB`):** eleva o `BSS ≥ 2 mm` em **`+10,1 pp`** em `6 h` (`0,2682`), **`+7,4 pp`** em `24 h` (`0,4108`, superando `XGBoost COM WN3` em `D0..D-4`) e **`+19,3 pp`** em `D-1 19h BRT` nos `32` picos (`0,3723`, mais que o dobro do atual), lidera em correlação linear `r` nos volumes de secagem (`24 h / 48 h / 72 h` chuvosos) e, sob `WN3 = NaN`, **supera o `XGBoost SEM WN3` dedicado** em `6 h` (`0,2333` vs `0,2304`, vencendo `6/7` horizontes) sendo **`16,3×` menor** e **`6,2×` mais rápido** em CPU.

## O que muda

### Dentro de escopo
1. **Novo pacote modular `src/aresta_pipelines/consenso/` (sobre `modelos_onnx/nucleo_mlp_onnx.py`):**
   - `pilares_canonicos.py`: catálogo dos `12` pilares canônicos e `4` modelos descartados, contratos de entrada (`86` cols Secagem, `107` cols Chuva `6 h`, `86` cols Chuva `24 h`), extrator `NaN`-safe e física termodinâmica exata (Magnus-Tetens `UR`/`VPD` e radiação astronômica `TOA 3 h`).
   - `consenso_secagem_onnx.py`: arquitetura `MLP Wide & Deep Multi-Head ONNX` (`opset 17`, zero `PyTorch`), âncoras dinâmicas ponderadas por precisão (`T -6,5`, `Td -3,2`, `W`, `Rad 3h`), invariantes físicos no grafo (`Td <= T`, `W >= 0`, `0 <= Rad <= TOA`), *Structured Model Dropout* e inferência operacional CPU com alerta Sentry sob `WN3 = NaN`.
   - `consenso_chuva_onnx.py`: arquitetura `MLP Wide & Deep Residual Multi-Head ONNX` (`opset 17`, `6 h` e `24 h`), âncora dinâmica de chuva, *Temperature Scaling* e fator de Jensen condicionais a `IsNaN(wn3_imerg)`, monotonicidade estrutural (`0 <= p10 <= p2 <= p02 <= 1`, `chuva_mm >= 0`) no grafo e inferência operacional CPU com alerta Sentry sob `WN3 = NaN`.
2. **Documentação completa co-locada:**
   - Fichas Técnicas humanas co-locadas `consenso_secagem_v1_mlp_onnx.md`, `consenso_chuva_6h_v1_mlp_onnx.md` e `consenso_chuva_24h_v1_mlp_onnx.md` validadas automaticamente em CI por `tests/validador_fichas_tecnicas.py`.
   - Atualização de `README.md` e `arquitetura_mlp_multihead_onnx.md` com todos os contratos de entrada/saída e comandos CLI.
3. **CLIs de treino/exportação com guarda Sentry:** `scripts/treinar_consenso_secagem_v1.py` e `scripts/treinar_consenso_chuva_v1.py`.
4. **Publicação local (gitignored)** dos 3 artefatos GPU validados em `dados/modelos/consenso_v1/` com smoke-test CPU real.
5. **Aderência integral ao `AGENTS.md`:** 100% PT-BR, zero ASCII art, TDD estrito, espelhamento 1:1 (`_test.py`), 100% de cobertura comportamental, zero mocks internos e SPDX `MPL-2.0`.

### Fora de escopo
- Refresh v2 do modelo de raios 7d (Fase 4C, próxima PR).
- Contratos `aresta_api`, backend de borda (`aresta_backend`) e UI no `aresta_app` (requerem PMA posterior).
