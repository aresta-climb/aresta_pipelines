# Proposta: Previsão Multi-Modelo de Raios até 7 Dias (`MLP Residual Multi-Head ONNX v1`)

## Por quê

Modelos numéricos isolados de clima (como `CAPE` bruto do `ECMWF IFS`) falham na detecção probabilística de tempestades elétricas sobre áreas serranas de escalada no Brasil (`BSS` negativo nos `32` picos públicos e até `87%` de falso alarme no turno da manhã). Por outro lado, o estudo empírico de 7 dias (`6–168 h`, `5.050.422` blocos de `6 h` alinhados em BRT sobre `573` pontos públicos) demonstrou que uma **MLP Residual Multi-Head exportada em ONNX (`378 KB`)** combinando as `11` fontes já coletadas no Data Lake v2:
- **Vence `LightGBM` e `XGBoost` em todos os 8 horizontes (`D0` até `D-7`) nos `32` picos públicos** (`AUC = 0,9203 / BSS = +54,5%` em `D0 06h BRT` até `AUC = 0,8471 / BSS = +35,7%` em `D-7`), mantendo `AUC = 0,8989` na manhã de `D+1` para planejamento de *alpine start*;
- **Consome `~3×` menos RAM (`61 MB` vs `176–180 MB`), executa `9,4×` mais rápido na CPU (`0,28 ms` para os `32` picos)** e prevê os **3 alvos simultaneamente** (`≤ 25 km`, `≤ 15 km` no paredão e tempestade forte `N ≥ 10`) em um único arquivo portátil de `378 KB`, sem `PyTorch` nem `scipy` no runtime de inferência.

## O que muda

Em total aderência ao `AGENTS.md` (100% PT-BR, TDD estrito, espelhamento 1:1 `_test.py`, `100%` de cobertura comportamental, zero mocks, cabeçalhos SPDX `MPL-2.0` e observabilidade Sentry):
1. **Engenharia de features multi-modelo `6–168 h` (`src/aresta_pipelines/raios/features_raios_7d.py`):** define as `106` features canônicas das `11` fontes (incluindo `NOAA GEFS`, `ECMWF IFS ENS`, `AIFS ENS`, `WeatherNext 3`, `ECMWF IFS`, `DWD ICON`, `GFS`, `ARPEGE`, `UKMO`, `CMA`), agregações `NaN`-safe e mapeamento de turnos BRT (`00–06`, `06–12`, `12–18`, `18–24`).
2. **Modelo `MLP Residual Multi-Head ONNX` com *Temperature Scaling* (`src/aresta_pipelines/raios/modelo_mlp_onnx.py`):** normalização, máscara explícita de `NaN`, blocos residuais com `LayerNorm` + `SiLU`, calibração por temperatura em cada cabeça, exportação direta ONNX opset 17 (sem `PyTorch`), treino determinístico em NumPy para testes/CI e inferência CPU em mini-lotes via `onnxruntime`.
3. **Classificador de UX calibrado e combinação diária `06h–18h BRT` (`src/aresta_pipelines/raios/classificador_ux_raios.py`):** traduz as 3 probabilidades calibradas nos 4 níveis humanos (`baixo < 15%`, `atencao 15–40%`, `alto 40–70%`, `muito_alto >= 70%`), bandeira de tempestade forte (`p_forte >= 50%`), faixa de confiança do horizonte (`firme D0–D2`, `planejamento D3–D5`, `tendencia D6–D7`), combinação diária `06h–18h BRT` e sinalização de *alpine start* (`manhã baixa + tarde alta/muito alta`).
4. **Validação espacial 5-Fold (`0,5°`) e Ficha Técnica co-locada (`src/aresta_pipelines/raios/avaliacao_raios_5fold.py` e `mlp_raios_multihead_7d_v1.md`):** métricas OOF (`AUC`, `PR-AUC`, `Brier`, `BSS`, `ECE`, `CSI*`, `POD*`, `FAR*`), auditoria por faixa de UX e CLI `scripts/treinar_previsao_raios_v1.py` protegida por `executar_com_guarda_sentry`.

## Escopo e Limites (Fora de Escopo)

- **Dentro do escopo:** pipeline offline/local em `aresta_pipelines` (código modular, testes 100%, ficha técnica co-locada e materialização local do modelo calibrado `.onnx` em `dados/modelos/previsao_raios_v1/`).
- **Fora do escopo:** alterações de contrato em `aresta_api`, telas Flutter em `aresta_app`, ou deploy de Edge Function/Worker em `aresta_backend` (que exigirão PMA dedicada quando levarmos a previsão de raios ao aplicativo).
- **Privacidade estrita:** nunca versionar `dados/` nem usar registros privados (`residencia_camera`).
