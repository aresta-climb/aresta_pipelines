# Ficha Técnica — `inpe_merge_calibrado_v1`

## Objetivo

Corrigir o viés multiplicativo regional severo do produto `CPTEC/INPE MERGE` bruto (`-15%` no Sul até `-43%` no Norte) mantendo `0,0 mm` estritamente zerado, para permitir benchmarking justo de uma fonte única e comparações controladas contra a fusão multi-fonte.

## Fontes de Entrada

- `dados/parquet/observacoes/inpe_merge/` (`hora_fim_utc` convertida para início canônico UTC).
- `combinado_pontual_v1` (alvo observacional pontual em blocos de `6 h`).

## Regras de Limpeza e Método

1. Alinha cada estação ao pixel `0,10°` correspondente (`xx.x5`) do `INPE MERGE` sem alterar o dataset bruto `inpe_merge`.
2. Aplica **Quantile Mapping Regional preservador de zeros (`0 -> 0`)** via `calibracao_satelites.py`: mapeia `101` quantis empíricos positivos por macro-região brasileira (`Norte`, `Nordeste`, `Centro-Oeste`, `Sudeste`, `Sul` + fallback `Nacional`) com extrapolação linear na cauda extrema.
3. Todas as séries históricas salvas em `inpe_merge_calibrado_v1` são geradas estritamente **fora da amostra** via `GroupKFold(5)` por blocos de `0,5° × 0,5°`, e o artefato operacional final é salvo em `inpe_merge_qm_regional.json` (`~44 KB`).

## Métricas Validadas Out-of-Fold

- **Viés multiplicativo nacional (`6 h`):** corrigido de `0,81×` (bruto) para **`1,00×`** (faixa regional `[0,98×; 1,02×]`, zerando o déficit de `-43%` no Norte).
- **Correlação e detecção (`6 h`, 5-Fold espacial):** `r = 0,865`, `CSI ≥ 2 mm = 0,695` (`+0,6 pp` sobre o bruto), preservando `100%` dos zeros secos (`0 -> 0`).

## Limitações Conhecidas

- Por ser uma transformação monotônica de fonte única, não corrige erros de detecção espacial/fase do `INPE MERGE` nem substitui o ganho da fusão com `PARDIG-NRT` e `GOES-19 GLM` (`combinado_areal_0p10_v1`).
- Em produção, o `INPE MERGE` possui atraso operacional fixo de `4 h 26 min`.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
