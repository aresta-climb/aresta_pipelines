# Ficha Técnica — `raios_glm_horario_v1`

## Objetivo

Fornecer o **Golden Label observacional de tempestades elétricas** para todos os `573` pontos públicos do Recorte A (`32` picos de escalada + `541` estações INMET), agregando com precisão geodésica todos os flashes reais detectados pelo sensor orbital `NOAA GOES-19 GLM` em múltiplas distâncias e derivando os rótulos canônicos de `3 h` e `6 h`.

## Fontes de Entrada

- `dados/parquet/observacoes/goes19_glm/**/flashes.parquet` (`103,1M` flashes individuais, cadência de `20 s`, descargas nuvem-solo `CG` + intranuvem `IC`, latência real `10–28 s` na AWS S3).
- `dados/parquet/malha/pontos_recorte_a.parquet` (somente registros públicos `origem IN ('pico', 'inmet')`).

## Regras de Limpeza e Método

1. Projeta coordenadas geográficas em vetores cartesianos 3D na esfera terrestre ($R = 6.371,0088\text{ km}$) e indexa os pontos públicos em uma `scipy.spatial.cKDTree` (`golden_label_glm.py`), calculando distâncias geodésicas exatas por arco de corda até `50 km`.
2. Atribui cada flash à sua hora canônica UTC exata (`DATE_TRUNC('hour', timestamp_utc AT TIME ZONE 'UTC')`), tratando flashes na fronteira de `23:59:59 UTC` sem duplicatas entre partições diárias.
3. Persiste na tabela horária (`raios_horario.parquet`) as contagens brutas `flashes_{10,15,25,35,50}km`, a energia óptica acumulada `energia_fj_{15,25}km` e a distância do raio mais próximo `dist_min_km` (nula quando não há flashes em `≤ 50 km`).
4. Deriva rótulos canônicos em blocos disjuntos de `3 h` e `6 h` (`rotulos_3h.parquet`, `rotulos_6h.parquet`):
   - `tempestade_25km_n2`: alvo principal de avaliação NWP (`>= 2` flashes em `≤ 25 km`, suprimindo flashes ópticos isolados).
   - `tempestade_15km_n2`: alvo secundário de impacto direto no paredão (`>= 2` flashes em `≤ 15 km`).
   - `tempestade_forte_25km_n10`: classe de tempestade elétrica severa (`>= 10` flashes em `≤ 25 km`).

## Métricas Validadas Out-of-Fold

- **Completude temporal no Recorte A (set–dez/2026):** `99,96%` (`2.831/2.832` horas UTC com atividade nacional monitorada; zero duplicatas em fronteiras diárias).
- **Validação cruzada física contra `PARDIG-NRT`:** `95,5%` dos blocos de 15 min com `>= 2` flashes em `≤ 10 km` registram chuva PARDIG `≥ 0,2 mm` em `≤ 15 km` (razão de verossimilhança `14×` na célula central).
- **Otimização de Golden Label para NWP:** `25 km | 3 h e 6 h | N >= 2` maximizou o `ETS` do `DWD ICON weather_code` (`0,1453`) e reduziu penalidades artificiais de erro de fase de `1 h` (`+145%` de `CSI` ao sair de `1 h` para `6 h`).

## Limitações Conhecidas

- O sensor óptico GLM possui resolução nativa de `~8–14 km` no Brasil e detecta descargas intranuvem (`IC`) e nuvem-solo (`CG`) indistintamente — o que é desejável para segurança de escalada (raios `IC` precedem `CG` em 5–15 min), mas não distingue polaridade nem corrente de pico.
- Não mede cobertura de nuvens ou precipitação sem atividade elétrica.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
