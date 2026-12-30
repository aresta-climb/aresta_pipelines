# Ficha Técnica — `consenso_chuva_6h_v1_mlp_onnx` (Consenso de Chuva 7d — Turnos `6 h BRT`)

## Objetivo

Prever em um único artefato ONNX (`313,2 KB`, `opset 17`, zero `PyTorch`/`XGBoost`) a lâmina de chuva (`chuva_mm`) e as probabilidades calibradas de molhar a rocha (`>= 0,2 mm`), encharcar (`>= 2 mm`) e temporal (`>= 10 mm`) por **turno de `6 h` em horário de Brasília** (`00–06h`, `06–12h`, `12–18h`, `18–24h BRT`) de **`D0 06h` até `D-6 19h BRT`**, respeitando o `created_at_utc` real de cada modelo.

## Fontes de Entrada

Tensor `features` `float32[batch, 107]` na ordem de `COLUNAS_CHUVA_6H_107` (`aresta_pipelines.consenso.pilares_canonicos`), preservando `NaN` nativo:
- **`95` colunas brutas dos `12` pilares canônicos** (`wn3`, `aifs_ens`, `aifs_single`, `hgefs`, `aigfs`, `aicon`, `ifs_ens`, `gefs`, `ifs`, `icon`, `gfs`, `ukmo`), incluindo lags/leads `±6 h` por modelo;
- **`12` colunas de contexto:** `lead_consulta_h`, `horizonte_dias`, `sin_hora_brt`, `cos_hora_brt`, `alt_km`, one-hot das `5` macro-regiões (`N..S`), `latitude` e `longitude` (**zero `sin_doy/cos_doy`**);
- Alvo de treino validado empiricamente: **`combinado_pontual_v1`** (`1.467.715` blocos `6 h` OOF em `4.130` estações limpas; avaliação adicional nos **`32` picos públicos** sobre `combinado_hibrido_v2`).

## Método

Detalhes arquiteturais em [arquitetura_mlp_multihead_onnx.md](../modelos_onnx/arquitetura_mlp_multihead_onnx.md):
1. **Camada Dinâmica Cross-Model e Âncora de Chuva no Grafo ONNX:** máscara `IsNaN` + âncora ponderada por precisão sobre os `13` sinais de precipitação dos `12` pilares vivos, sem qualquer média pré-calculada externa.
2. ***Wide & Deep* Residual + *Structured Model Dropout*:** ramo linear *Wide* + backbone residual *Deep* treinado com quedas simuladas de `WeatherNext 3`, `AIFS`, `IFS+ICON+GFS` e quedas severas simultâneas.
3. **Calibração e Invariantes Estruturais no Grafo:** *Temperature Scaling* e fator de Jensen condicionais a `IsNaN(wn3_imerg)`, monotonicidade `0 <= p10 <= p2 <= p02 <= 1` (`Min`/`Clip`) e `chuva_mm >= 0`.

## Métricas Validadas Out-of-Fold

Validação cruzada **5-Fold Espaço-Temporal Estrita (`±2 d` embargo, `1.467.715` obs em estações + `70.720` blocos nos `32` picos v2)**:

| Recorte / Cenário | Consenso Atual (`6 NWPs`) | `XGBoost` (`COM` / `SEM`) | **`MLP ONNX v1` (Completo)** | **`MLP ONNX v1` (`WN3 = NaN`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Estações `6 h` — `BSS ≥ 2 mm`** | `0,1673` | `0,2698` / `0,2304` | **`0,2682`** (`+10,1 pp`) | **`0,2333`** *(vence XGB SEM!)* |
| **Estações `6 h` — `ECE ≥ 2 mm` / `Viés`** | `0,0131` / `1,04×` | `0,0043` / `0,99×` | **`0,0047`** / **`0,9986×`** | **`0,0025`** / `0,99×` |
| **Queda Severa `WN3+IFS+ICON = NaN`** | — | `0,2304` *(SEM WN3)* | — | **`0,2313`** *(vence XGB SEM!)* |
| **`32` Picos v2 — Global 85 d (`BSS_soft`)** | `0,1196` | `0,2350` / `0,1876` | **`0,2347`** (`AUC 0,8117`) | **`0,1820`** (`AUC 0,7873`) |
| **`32` Picos v2 — `D-1 19h BRT` (`BSS_soft`)** | `0,1789` | `0,3851` / — | **`0,3723`** (`+19,3 pp`) | **`0,2528`** (`AUC 0,8321`) |
| **`32` Picos v2 — `D0 06h BRT` (`BSS_soft`)** | `0,2253` | `0,3923` / — | **`0,3739`** (`+14,9 pp`) | **`0,2825`** (`AUC 0,8394`) |

Auditoria CPU (`onnxruntime` 1 thread): **`313,2 KB`** (`16,3×` menor que `XGBoost COM+SEM`), **`0,260 ms`** para `32` picos (`6,2×` mais rápido), `max |Δ| = 1,53 × 10⁻⁵`, **`0` violações físicas**.

## Limitações Conhecidas

- Treinado em `85` dias (`04/10–27/12/2026`); precisa de retreinamento com `12` meses completos para cobrir o inverno seco e incorporar `CPTEC WRF 7 km`, `MONAN 10 km` e `ECMWF IFS-ENS 12Z`.
- Não substitui o monitoramento ao vivo (nowcasting `0–2 h` com radar/satélite) em pancadas convectivas de verão.

## Comando de Reprodução

```powershell
uv run --no-sync python -u scripts/treinar_consenso_chuva_v1.py --escala 6h
```
