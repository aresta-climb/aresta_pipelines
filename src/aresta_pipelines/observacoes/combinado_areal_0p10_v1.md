# Ficha Técnica — `combinado_areal_0p10_v1`

## Objetivo

Produzir a melhor estimativa observacional areal em grade `0,10°` (~11 km) para todo o Brasil, fundindo `INPE MERGE`, `Google PARDIG-NRT` e `NOAA GOES-19 GLM` de forma estritamente causal (`t-1, t`) e validada fora da amostra em 5-Fold espacial (`0,5° × 0,5°`), entregando tanto a lâmina esperada (`chuva_mm`) quanto probabilidades calibradas de chuva pontual (`P ≥ 0,2 mm`, `P ≥ 2 mm` e `P ≥ 10 mm`).

## Fontes de Entrada

- `CPTEC/INPE MERGE` (chuva horária fundida satélite + pluviômetros, alinhada em UTC).
- `Google PARDIG-NRT` (chuva 15 min de satélite IA).
- `NOAA GOES-19 GLM` (`raios_glm_horario_v1`: contagem de flashes em `25 km`).
- `NASA GPM IMERG Late` (utilizado exclusivamente no perfil de contingência `satelite_puro` quando `INPE MERGE` estiver indisponível).
- `combinado_pontual_v1` (alvo de treinamento e validação espacial fora da amostra).

## Regras de Limpeza e Método

1. Agrupa estações em blocos espaciais disjuntos de `0,5° × 0,5°` (~55 km) via `GroupKFold(5)` para garantir **zero vazamento espacial** entre pares próximos de `INMET` e `CEMADEN`.
2. Utiliza exclusivamente entradas causais `(t-1, t)` (bloco atual e bloco imediatamente anterior) + contexto espaço-temporal (`sin/cos hora UTC`, `latitude`, `longitude`, `macro_regiao`), permitindo aplicar o mesmo modelo tanto no passado quanto em produção sem esperar a janela futura `t+1`.
3. O motor principal é o **`XGBoost Two-Stage Hurdle Causal`** (`xgboost_hurdle_causal_v1`), acompanhado do perfil de contingência `satelite_puro` (reportando automaticamente ao Sentry quando acionado) e do exportador opcional `mlp_residual_onnx_v1`.
4. Garante probabilidades monotônicas (`0 <= prob_chuva_10mm <= prob_chuva_2mm <= prob_chuva_0p2mm <= 1`) e lâmina estritamente não negativa.

## Métricas Validadas Out-of-Fold

- **Execução reproduzida pelo pipeline (`construir_golden_set_v1.py`, `1.581.175` blocos `6 h` OOF 5-Fold com correção de Jensen/Duan):**
  - Perfil `com_merge`: `r = 0,8783`, `MAE geral = 0,5003 mm`, **`viés multiplicativo = 0,9940×`** (`-0,6%`).
  - Perfil contingência `satelite_puro` (sem `INPE MERGE`): `r = 0,7967`, `MAE geral = 0,7538 mm`, **`viés multiplicativo = 0,9953×`** (`-0,5%`).
- **Benchmark estendido 5-Fold com features regionais extras (`6 h` / `24 h`):** `r = 0,890` (`6 h`) / `0,916` (`24 h`), `CSI ≥ 2 mm = 0,708`, `MAE (dias ≥ 1 mm) = 2,99 mm`, `ECE = 0,0018`, elevando `r` no Norte de `0,712` (`INPE MERGE` bruto) para **`0,806`** e corrigindo o viés de `0,57×` para **`0,96×`**.

## Limitações Conhecidas

- Representa a estimativa ótima na escala de `0,10°` (~11 km) para locais sem pluviômetro próximo; quando existe pluviômetro saudável a `≤ 10 km` do pico, `combinado_hibrido_v1` adiciona refinamento local.
- Em operação ao vivo, depende da latência de publicação de `INPE MERGE` (`4 h 26 min`) e `PARDIG-NRT` (`4,73 h` mediano), servindo para secagem da rocha e validação, não para *nowcasting* em minutos.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
