# Ficha Técnica — `pardig_nrt_calibrado_v1`

## Objetivo

Ajustar a distribuição de intensidades do produto satelital puro `Google DeepMind PARDIG-NRT` por macro-região brasileira mantendo zeros exatos (`0 -> 0`) e preservando o dataset bruto `google_pardig` com sua máscara explícita de lacunas HTTP 404.

## Fontes de Entrada

- `dados/parquet/observacoes/pardig_nrt/` (`dados.parquet` em grade inteira `0,10°` + `quadros.parquet` para máscara de integridade).
- `combinado_pontual_v1` (alvo observacional pontual em blocos de `6 h`).

## Regras de Limpeza e Método

1. Preserva o `google_pardig` bruto intocado e materializa `google_pardig/mascara_integridade_horaria.parquet` marcando explicitamente horas com menos de `4/4` quadros válidos de 15 minutos.
2. Ajusta **Quantile Mapping Regional preservador de zeros (`0 -> 0`)** via `calibracao_satelites.py` em `GroupKFold(5)` por blocos espaciais de `0,5° × 0,5°` (~55 km).
3. Salva a série out-of-fold calibrada em `pardig_nrt_calibrado_v1` e o artefato JSON operacional em `pardig_nrt_qm_regional.json`.

## Métricas Validadas Out-of-Fold

- **Desempenho base (`6 h` / `24 h`, 5-Fold espacial):** `r = 0,788` (`6 h`) / `0,835` (`24 h`), `viés = 0,99×–1,00×` após calibração regional, eliminando distorções de cauda em chuva fraca/garoa.
- **Integridade de quadros no Recorte A:** `11.323/11.328` quadros válidos (`99,96%`, com as `5` lacunas 404 explicitamente sinalizadas).

## Limitações Conhecidas

- O `PARDIG-NRT` é publicado pelo Google em 4 lotes diários (a cada 6 h) com atraso mediano de `4,73 h` (`2,2–7,5 h`), sendo adequado para diagnóstico de secagem e calibração histórica, não para alertas *nowcasting* em tempo real.
- Por ser satélite puro, apresenta menor correlação que a fusão com `INPE MERGE` e `GOES-19 GLM`.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
