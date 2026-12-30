# Ficha Técnica — `combinado_areal_0p10_v2`

## Objetivo

Fornecer a estimativa observacional areal unificada de chuva em resolução `0,10°` (~11 km) e blocos `6 h` UTC (com agregação `24 h`) sobre todo o Brasil, combinando os produtos de satélite/pluviômetro (`INPE MERGE`, `Google PARDIG-NRT`, `NASA GPM IMERG Late`) e atividade elétrica real (`NOAA GOES-19 GLM`) através de um **único artefato `MLP Residual Multi-Head ONNX v2` (`287,3 KB`)** resiliente a quedas de qualquer sensor.

## Fontes de Entrada

- `inpe_merge` (`0,10°`, horário, satélite + pluviômetros GTS/CPTEC) e lag contíguo `t - 6 h` (`merge_mm`, `merge_lag1_mm`);
- `google_pardig` (`0,10°`, 15 min IA) + máscara explícita de lacunas `404` (`pardig_mm`, `pardig_lag1_mm`);
- `nasa_imerg_late` (`0,10°`, 30 min) + índice de qualidade (`imerg_mm`, `imerg_lag1_mm`, `imerg_qualidade`);
- `raios_glm_horario_v1` (**NOAA GOES-19 GLM**, `<= 25 km` calculado geodésicamente para **todos os `4.615` alvos públicos**: `INMET`, `CEMADEN` e `32` picos, zero `residencia_camera`, com `+176.328` blocos elétricos no `CEMADEN` recuperados em relação à v1);
- Alvo de treino/auditoria: `combinado_pontual_v1` (`1.581.175` blocos `6 h` em `4.583` estações limpas `INMET + CEMADEN`).

## Regras de Limpeza e Método

1. **Preservação de `NaN` autêntico e lags contíguos:** blocos `6 h` com contagem horária incompleta em `INPE MERGE`, `PARDIG-NRT` (quadros `404`) ou `GOES-19 GLM` permanecem `NaN` (jamais `0,0`). Todos os lags `t - 6 h` são calculados sobre a grade temporal completa contígua antes do join com as estações.
2. **Modelo único unificado (ver [arquitetura_mlp_multihead_onnx.md](../modelos_onnx/arquitetura_mlp_multihead_onnx.md)):** `combinado_areal_v2_mlp_onnx.onnx` (`18` entradas puras sem `sin_doy/cos_doy` e sem `altitude_m`), máscara `IsNaN` explícita, `2` blocos residuais (`H = 128`), *Temperature Scaling* e fator de Jensen condicionais a `IsNaN(merge_mm)`, e invariantes físicos estruturais (`chuva_mm >= 0`, `0 <= p10 <= p2 <= p02 <= 1`) embutidos no grafo ONNX opset 17.
3. **Resiliência operacional:** ausência de `INPE MERGE` ou `PARDIG-NRT (404)` é absorvida automaticamente no mesmo arquivo `.onnx`, registrando `modo_fusao = "mlp_onnx_v2_sem_merge"` com reporte ao Sentry quando `INPE MERGE` faltar.

## Métricas Validadas Out-of-Fold

Validação oficial **5-Fold Espaço-Temporal Estrita (`±2 d` embargo, `315.224` obs)** e ponte histórica **5-Fold Espacial (`1.581.175` obs)**:

| Protocolo / Cenário | `r (6 h)` | `MAE (6 h)` | `Viés` | `CSI ≥ 2 mm` | `ECE ≥ 0,2` | `r (24 h)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ET Estrito `±2 d` — Completo (`MLP ONNX v2`)** | **`0,8757`** | **`0,5133 mm`** | `1,018×` | **`0,704`** | **`0,00291`** | **`0,9059`** |
| **ET Estrito `±2 d` — Queda `PARDIG 404` (`NaN`)** | **`0,8647`** | `0,5238 mm` | **`0,999×`** | `0,696` | `0,00305` | `0,8959` |
| **ET Estrito `±2 d` — Queda `MERGE = NaN` (Sat. Puro)** | `0,7832` | **`0,7860 mm`** | `1,016×` | `0,574` | **`0,00493`** | `0,8307` |
| **Ponte 5-Fold Espacial (`1,58M`) — Completo** | **`0,8854`** | **`0,4817 mm`** | **`0,9997×`** | **`0,709`** | `0,00137` | **`0,9135`** |
| **Ponte 5-Fold Espacial (`1,58M`) — `MERGE = NaN`** | **`0,8005`** | **`0,7398 mm`** | **`1,0024×`** | **`0,583`** | **`0,00169`** | **`0,8466`** |

Superou o `XGBoost Hurdle v1` nas **5 macro-regiões do Brasil simultaneamente** (Norte `+0,0178` em `r`, Centro-Oeste `+0,0135` em `r`) com **`0` violações físicas**.

## Limitações Conhecidas

- Escala espacial de `0,10°` (~11 km) suaviza picos convectivos localizados abaixo de `5 km` (refinados na camada seguinte `combinado_hibrido_v2`).
- Harmônicos anuais (`sin_doy/cos_doy`) foram intencionalmente omitidos até completar `12` meses de histórico no Data Lake v2.

## Comando de Reprodução

```powershell
uv run --no-sync python -u scripts/construir_golden_set_v2.py
```
