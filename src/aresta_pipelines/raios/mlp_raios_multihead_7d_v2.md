# Ficha Técnica — `mlp_raios_multihead_7d_v2` (Previsão Multi-Modelo de Raios `6–168 h`)

## Objetivo

Fornecer previsões probabilísticas calibradas de risco de tempestade elétrica para os **próximos 7 dias (`6–168 h`)**, alinhadas aos turnos do escalador em horário de Brasília (`Manhã 06h–12h`, `Tarde 12h–18h`, `Noite 18h–24h`, `Madrugada 00h–06h` e combinação do **dia inteiro `06h–18h BRT`**), em um único artefato portátil **ONNX opset 17 (`403,2 KB`)** alinhado aos `12` pilares canônicos do Aresta Climb, com resiliência nativa a queda total de `WeatherNext 3` (`WN3 = NaN`) e **`0` violações físicas de inclusão de conjuntos**.

## Fontes de Entrada

Tensor único `features` `float32[batch, 96]` na ordem de `COLUNAS_FEATURES_RAIOS_7D_V2` (`aresta_pipelines.raios.features_raios_7d`), preservando `NaN` autêntico (**zero pré-agregação externa, zero `ARPEGE`/`CMA`, zero `sin_doy/cos_doy`**):
- **`90` colunas individuais dos `12` pilares canônicos + `ifs025` CAPE:** `WeatherNext 3`, `ECMWF AIFS ENS`, `ECMWF IFS ENS`, `NOAA GEFS`, `ECMWF IFS O1280`, `ECMWF IFS 0.25` (CAPE), `DWD ICON Global Native` (coalescido), `NOAA GFS`, `UKMO 10 km` (`54 h`), `ECMWF AIFS 0.25 Single`, `DWD AICON`, `NOAA AIGFS` e `NOAA HGEFS`;
- **`6` colunas de contexto diurno/geográfico/horizonte:** `sin_hora_brt`, `cos_hora_brt`, `hora_brt_centro`, `latitude`, `longitude`, `lead_inicio_h`;
- **Alvo observacional:** `raios_glm_horario_v1` (**NOAA GOES-19 GLM**, `5.050.422` blocos `6 h BRT` sobre os dados corrigidos pós-PR #22, `573` pontos públicos = `541` INMET + `32` picos públicos, zero registros `residencia_camera`).

## Método

Detalhes arquiteturais em [arquitetura_mlp_multihead_onnx.md](../modelos_onnx/arquitetura_mlp_multihead_onnx.md):
1. **Arquitetura `MLP Wide & Deep Residual Multi-Head ONNX v2`:** pré-processamento + máscara `IsNaN` explícita + âncoras dinâmicas ponderadas por precisão (`log1p(CAPE)`, `log1p(prec)`, `p90`, probabilidades) recalculadas exclusivamente sobre fontes vivas dentro do grafo ONNX `opset 17` → `Wide` linear + `Deep` Pre-LN `SiLU` (`H = 128`, `2` blocos residuais, `90.829` parâmetros).
2. ***Structured Model Dropout* na GPU:** simula quedas totais de `WeatherNext 3`, `ECMWF`, `DWD ICON`, ensembles e quedas severas simultâneas durante o treino — eliminando o colapso de `-42%` BSS que a `v1` sofria sob `WN3 = NaN`.
3. **Calibração Condicional e Invariantes Físicos Estruturais no Grafo ONNX:**
   - *Temperature Scaling* condicional a `IsNaN(wn3_chuva_sum)`: `T_com_wn3 = [1,0781, 1,0675, 1,0755]` e `T_sem_wn3 = [1,0414, 1,0424, 1,0549]`;
   - Inclusão física de conjuntos imposta por `Min` no grafo (`0 <= p_15km_n2 <= p_25km_n2 <= 1` e `0 <= p_25km_n10 <= p_25km_n2 <= 1`), eliminando `1.561` violações físicas da `v1` para **`0` violações** (inclusive sob `100% NaN`).

## Métricas Validadas Out-of-Fold

Validação oficial **5-Fold Espaço-Temporal Estrita (`±2 d` embargo, `N_oof = 1.010.100`)** comparando `v1` vs `v2`:

| Cenário (`5-Fold ST ±2 d`, `25 km N ≥ 2`) | `v1` (dados antigos) | `v1` (pós-PR #22) | **`v2` Campeã (`403 KB`)** | Ganho `v2` vs `v1` corrigido |
| :--- | :---: | :---: | :---: | :--- |
| **Completo (Normal)** | `0,8861` / `+32,12%` / `0,0070` | `0,8863` / `+32,32%` / `0,0047` | **`0,8913` / `+33,44%` / `0,0025`** | **`+1,12 pp` BSS (`-47%` ECE)** |
| **Queda Total `WN3 = NaN`** | `0,6916` / `-0,40%` / `0,0894` | `0,6858` / `-0,66%` / `0,0878` | **`0,8756` / `+29,19%` / `0,0059`** | **`+29,85 pp` BSS (`+0,190` AUC!)** |
| **Queda `ECMWF` (todos)** | `0,8693` / `+30,24%` | `0,8752` / `+31,10%` | **`0,8883` / `+32,65%`** | **`+1,55 pp`** *(vence `v1` completo!)* |
| **Queda Severa `WN3+ICON+GFS`** | `0,6691` / `-2,92%` | `0,6503` / `-4,17%` | **`0,8724` / `+28,29%`** | **`+32,46 pp` BSS (`+0,222` AUC!)** |
| **`32` Picos `D0 06h` (Compl. / `WN3=NaN`)** | `+46,8%` / `—` | `+47,7%` / `-42,0%` | **`+48,9%` / `+38,6%`** | **`+1,2 pp` normal / `+80,6 pp` sem WN3** |
| **`32` Picos `D-7` (Compl. / `WN3=NaN`)** | `+16,6%` / `—` | `+17,5%` / `-35,2%` | **`+22,4%` / `+20,6%`** | **`+4,9 pp` normal / `+55,8 pp` sem WN3** |

Calibração UX (`32` picos `D0 06h BRT`, ST `±2 d`): **Baixo (`<15%`)** = **`2,89%`** (`0,58%` no pico); **Muito Alto (`>=70%`)** = **`89,55%`** (`73,13%` no pico, `82,09%` tempestade forte). ***Alpine Start***: **`96,11%`** das manhãs recomendadas ficam limpas com `68,33%` de acerto de raio à tarde. Auditoria CPU (`onnxruntime` 1 thread): **`403,24 KB`**, `max |Δ| = 2,26 × 10⁻⁶`, **`0,317 ms`** para `32` picos, **`0` violações físicas**.

## Limitações Conhecidas

- Treinado em `85` dias (`04/10–27/12/2026`); precisa ser retreinado após completar `12` meses no Data Lake v2 para cobrir integralmente o inverno seco e incorporar `GOES-19 ABI`, `CPTEC WRF 7 km`, `MONAN 10 km` e `ECMWF IFS-ENS 12Z`.
- Blocos de `6 h` orientam planejamento e *alpine start*; alertas minuto-a-minuto em parede cabem à camada de Nowcasting ao vivo (`GOES-19 GLM + ABI C13`).

## Comando de Reprodução

```powershell
uv run --no-sync python -u scripts/treinar_previsao_raios_v2.py
```
