# Ficha Técnica — `cemaden_limpo_v1`

## Objetivo

Fornecer a rede observacional pluviométrica de alta densidade **Tier B** do CEMADEN (`~4.600` estações no Brasil, com mediana de `6,5 km` dos 32 picos públicos), higienizada contra funis entupidos, básculas disparadas, overflows de contador e lacunas de telemetria.

## Fontes de Entrada

- **CEMADEN histórico (`dados/parquet/observacoes/cemaden/`):** registros de 10 minutos (chovendo) ou 60 minutos (seco) baixados manualmente do portal oficial em UTC.
- **Consenso satelital independente de auditoria:** `0,5 × Google PARDIG-NRT + 0,5 × NASA GPM IMERG Late`.

## Regras de Limpeza e Método

1. **Alinhamento horário estrito (`alinhamento_temporal.py`):** leituras em `(H-1:00, H:00]` UTC são agregadas à hora canônica `[H-1:00, H:00)` usando `DATE_TRUNC('hour', (timestamp_utc AT TIME ZONE 'UTC') - INTERVAL 1 SECOND)`, eliminando o deslocamento de 1 h frente ao INMET.
2. **Limites físicos (`qc_pluviometros.py`):** qualquer leitura `< 0 mm` ou `> 50 mm/10 min` (spikes/overflows de contador), hora `> 120 mm/h` ou dia `> 300 mm/24 h` marca o dia como `qc_aprovado = false` (`extremo_fisico`).
3. **Completude diária:** exige `>= 20` horas distintas com transmissão válida no dia UTC para distinguir dias secos reais de estações offline (`completude_insuficiente`).
4. **Regra simétrica em janela móvel de 31 dias (`±15 d`):** quando `max(S_sat, S_est) >= 50 mm`, reprova submedição (`S_est < 0,40 × S_sat`) e supermedição (`S_est > 2,50 × S_sat`), removendo tanto pluviômetros entupidos quanto básculas disparadas em meses secos.

## Métricas Validadas Out-of-Fold

- **Salto de correlação contra `inmet_limpo_v1` (todos os pares `≤ 5 km`, `24 h`):** de `r = 0,405` (`MAE = 3,02 mm/d`, bruto) para **`r = 0,905`** (`MAE = 1,72 mm/d`, **`viés = 1,003×`**, `CSI ≥ 1 mm = 0,793`).
- **Par mais próximo (`≤ 2 km`, `24 h`):** de `r = 0,797` para **`r = 0,951`** (`MAE = 1,12 mm/d`).
- **Escalas subdiárias (`≤ 1 / 2 / 5 km`, par mais próximo):** `6 h` atinge `r = 0,969 / 0,946 / 0,895` (`viés = 1,003×`); `1 h` atinge `r = 0,940 / 0,888 / 0,818` (`viés = 1,014×`).

## Limitações Conhecidas

- Estações urbanas/encostas (Classe 3–5 WMO) medem apenas precipitação (sem temperatura, umidade, vento ou radiação) e exigem filtragem contínua por maior incidência de obstruções físicas.
- Janelas muito secas (`max(S_sat, S_est) < 50 mm` em 31 dias) recebem `aprovado_janela_seca` porque não há sinal pluviométrico suficiente para diagnosticar entupimento.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
