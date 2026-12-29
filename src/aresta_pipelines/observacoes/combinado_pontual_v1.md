# Ficha Técnica — `combinado_pontual_v1`

## Objetivo

Unificar as redes pluviométricas limpas de solo (`inmet_limpo_v1` Tier A + `cemaden_limpo_v1` Tier B) em um único dataset pontual auditável nas escalas `1 h`, `6 h` e `24 h`, servindo como alvo principal de treinamento e validação espacial fora da amostra no Brasil inteiro.

## Fontes de Entrada

- `inmet_limpo_v1` (`chuva_horario.parquet`, `chuva_diario.parquet`).
- `cemaden_limpo_v1` (`chuva_horario.parquet`, `chuva_diario.parquet`).

## Regras de Limpeza e Método

1. Consolida verticalmente `inmet_limpo_v1` e `cemaden_limpo_v1` via `consolidar_combinado_pontual_v1` preservando intactas as colunas de auditoria (`origem_rede`, `qc_aprovado`, `qc_motivo`, `razao_sat_31d`, `sat_31d_mm`, `est_31d_mm`).
2. Permite recortar instantaneamente `Tier A` (`origem_rede == "inmet"`), `Tier B` (`origem_rede == "cemaden"`) ou `Tier A + B` sem reprocessamento.
3. Na escala de `6 h` (`chuva_6h.parquet`), exige `qc_aprovado == true` e no mínimo `5` horas válidas em cada bloco disjunto `[00, 06, 12, 18] UTC`.

## Métricas Validadas Out-of-Fold

- **Cobertura sobre os 32 picos públicos com estações limpas:** `12` (`37,5%`) a `≤ 5 km`, `22` (`68,8%`) a `≤ 10 km`, `26` (`81,3%`) a `≤ 20 km` e **`32/32` (`100%`) a `≤ 26,3 km`** (mediana `6,5 km`).
- **Base de treino/validação 5-Fold espacial (`0,5° × 0,5°`):** `1.571.388` blocos de `6 h` e `392.881` dias de `24 h` em `1.035` blocos espaciais no Recorte A.

## Limitações Conhecidas

- A densidade de pluviômetros é maior no Sudeste/Sul e menor na Amazônia/Nordeste semiárido, razão pela qual todas as avaliações de fusão e previsão devem ser estratificadas por macro-região.
- Mede a chuva pontual na localização da estação; para picos sem pluviômetro em cima da rocha, utilize `combinado_hibrido_v1`.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
