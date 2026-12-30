# Ficha Técnica — `mlp_raios_multihead_7d_v1` (Previsão Multi-Modelo de Raios `6–168 h`)

## Objetivo
Fornecer previsões probabilísticas calibradas de risco de tempestade elétrica para os **próximos 7 dias (`6–168 h`)**, alinhadas aos turnos do escalador em horário de Brasília (`Manhã 06h–12h`, `Tarde 12h–18h`, `Noite 18h–24h`, `Madrugada 00h–06h` e combinação do **dia inteiro `06h–18h BRT`**), em um único artefato portátil **ONNX opset 17 (`~378 KB`)** sem `PyTorch` nem `scipy` no runtime de produção.

## Fontes de Entrada
Consome `106` features (`83` base + `23` consensos `NaN`-safe) provenientes das **`11` fontes meteorológicas** já coletadas continuamente no Data Lake v2 (`aresta_pipelines`), respeitando o `created_at_utc` real de cada rodada:
- **Longo alcance (`6–168 h`):** `WeatherNext 3` (`0,10°`), `ECMWF AIFS ENS` (`51` m.), `ECMWF IFS ENS` (`51` m.), `NOAA GEFS` (`31` m.), `ECMWF IFS O1280` (`9 km`), `ECMWF IFS 0,25°`, `DWD ICON Global Native` (`13 km`) e `NOAA GFS` (`0,125°`/`0,25°`).
- **Reforço de curto/médio prazo (tratado via máscara explícita `NaN` quando expira):** `UKMO Global 10 km` (`54 h`), `Météo-France ARPEGE` (`102 h`) e `CMA GRAPES` (`120 h`).
- **Alvo observacional (verdade-base):** `raios_glm_horario_v1` (**NOAA GOES-19 GLM**, `103` milhões de flashes reais em `04/10–27/12/2026`, `573` pontos públicos = `32` picos públicos + `541` estações INMET, zero registros privados).

## Método
1. **Arquitetura `MLP Residual Multi-Head`:** pré-processamento (`mediana` + `log1p` nas variáveis de cauda longa + padronização z-score limitada a `[-10, 10]`) e **máscara explícita de ausência (`IsNaN`)** concatenada na entrada (`212` canais) embutidos diretamente no grafo ONNX → projeção linear `212 → 128` + `LayerNorm` + `SiLU` → `2` blocos residuais (`128 → 128`) → cabeça linear multi-tarefa `128 → 3`.
2. **Três cabeças simultâneas (`~0,28 ms` CPU para `32` picos, `~61 MB` RSS):**
   - `prob_raio_25km_n2`: probabilidade de `>= 2` flashes num raio de `25 km` (região do pico — selo principal);
   - `prob_raio_15km_n2`: probabilidade de `>= 2` flashes num raio de `15 km` (diretamente no paredão);
   - `prob_tempestade_forte_25km_n10`: probabilidade de `>= 10` flashes em `25 km` (tempestade forte).
3. **Calibração por *Temperature Scaling*:** um escalar positivo `T_k` ajustado Out-of-Fold por cabeça é embutido no grafo (`logits / T_k → Sigmoid`), preservando 100% da discriminação (`AUC-ROC`) e reduzindo o erro de calibração (`ECE`).
4. **Contrato Calibrado de UX (4 Níveis + Confiança de Horizonte + *Alpine Start*):**
   - **Baixo (`< 15%`)**, **Atenção (`15–40%`)**, **Alto (`40–70%`)** e **Muito Alto (`>= 70%`)** pela cabeça `25 km`;
   - Bandeira de **tempestade forte provável** quando a cabeça `N >= 10` atinge `>= 50%`;
   - Três horizontes de firmeza: **`firme` (`D0–D2`)**, **`planejamento` (`D3–D5`)** e **`tendencia` (`D6–D7`)**;
   - Recomendação automática de ***alpine start*** quando `manhã = baixo` e `tarde ∈ {alto, muito_alto}`.

## Métricas Validadas Out-of-Fold
Validação cruzada espacial estrita **5-Fold (`GroupKFold` por blocos `0,5° × 0,5°`)** sobre **`5.050.422` blocos de `6 h`** (`85` dias completos, `573` pontos públicos), simulando relógios causais reais (`created_at_utc`):

| Relógio Real de Decisão | `32` Picos (`MLP ONNX`): AUC / BSS / CSI* | `573` Pontos Brasil: AUC / BSS / CSI* | Contraste: `ECMWF CAPE` (`32` picos) |
| :--- | :---: | :---: | :---: |
| **`D0 06h BRT`** *(manhã do dia)* | **`0,9203` / `+54,5%` / `0,710`** | `0,9205` / `+49,3%` / `0,591` | `0,7606` / `-15,7%` |
| **`D-1 19h BRT`** *(véspera à noite)* | **`0,9059` / `+50,3%` / `0,700`** | `0,9157` / `+47,5%` / `0,582` | `0,7571` / `-13,5%` |
| **`D-3 19h BRT`** *(3 dias antes)* | **`0,8863` / `+45,0%` / `0,664`** | `0,8997` / `+42,6%` / `0,548` | `0,7463` / `-13,3%` |
| **`D-5 19h BRT`** *(5 dias antes)* | **`0,8702` / `+40,9%` / `0,632`** | `0,8847` / `+38,6%` / `0,524` | `0,7034` / `-19,2%` |
| **`D-7`** *(limite `00Z` / `159 h`)* | **`0,8471` / `+35,7%` / `0,611`** | `0,8664` / `+34,2%` / `0,498` | `0,6856` / `-23,4%` |

Taxas empíricas reais nas `2.720` tardes dos `32` picos públicos (`D0 06h` / `D-1 19h BRT`):
- **Baixo (`< 15%`):** `3,6–3,9%` em `≤ 25 km` e **`1,0–1,3%`** em cima do pico (`≤ 15 km`).
- **Atenção (`15–40%`):** `21–25%` em `≤ 25 km` e `11–14%` no pico.
- **Alto (`40–70%`):** `55–58%` em `≤ 25 km`, `37–39%` no pico e `46%` tempestade forte.
- **Muito Alto (`>= 70%`):** **`84–87%`** em `≤ 25 km`, **`71–74%`** no pico e **`78–80%`** tempestade forte (`~185` flashes de mediana).

Auditoria da exportação final calibrada (`scripts/treinar_previsao_raios_v1.py`, `5.050.422` blocos `6–168 h` completos):
- **Artefato ONNX opset 17:** `383.815 bytes` (`374,8 KB`), erro máximo de paridade NumPy vs `onnxruntime` CPU = **`5,36 × 10⁻⁷`**.
- **Temperaturas OOF ajustadas:** `[1,11745, 1,09248, 1,10373]`, reduzindo o `ECE` global da cabeça `25 km` de `0,01055` para **`0,00868`** (`AUC = 0,9113` / `0,9117` / `0,9159` nas 3 cabeças, `BSS = +39,05%` / `+34,00%` / `+36,26%`).

## Limitações Conhecidas
- Treinado sobre a primavera/início de verão (`out–dez/2026`, `85` dias). Precisará ser retreinado ao completar 12 meses no Data Lake v2 para cobrir integralmente a estação seca de inverno.
- Blocos de `6 h` não preveem o minuto exato da descarga elétrica (papel do **Nowcasting ao vivo** com `GOES-19 GLM + GOES-19 ABI C13`); em `D6–D7`, o erro de fase sinóptica (±24 h) eleva a taxa de falso alarme (`FAR ~35%` nos picos), motivo pelo qual exibe confiança `tendencia`.
- Não inclui ainda `CPTEC WRF 7 km` e `CPTEC MONAN 10 km` (recém-adicionados à coleta recorrente; entrarão na v2 após acúmulo histórico).

## Comando de Reprodução
```powershell
uv run python -u scripts/treinar_previsao_raios_v1.py
```
Saídas locais (gitignored) em `dados/modelos/previsao_raios_v1/`: `mlp_raios_multihead_7d_v1.onnx`, `manifesto.json`, `metricas_5fold.json` e cópia automática desta `FICHA_TECNICA.md`.
