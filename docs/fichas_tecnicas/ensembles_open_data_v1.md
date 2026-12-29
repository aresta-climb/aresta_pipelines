# Ficha Técnica: Ensembles Open Data v1 (`ensembles_open_data_v1`)

## 1. Objetivo

Coletar continuamente e a custo zero (`\$0,00`, sem cota de API) as previsões membro a membro de quatro ensembles meteorológicos globais diretamente nos buckets públicos **AWS Open Data** e **ECMWF Open Data (GCS)**, alimentando o Data Lake v2 do Aresta Climb no Cloudflare R2 privado (`aresta-clima-historico`) e, a partir de `D-2`, o arquivamento frio `.tar` POSIX `ustar` no Google Drive.

Esta migração libera > 70% da cota gratuita do Open-Meteo (`ensemble-api.open-meteo.com`), eliminando os erros `HTTP 429 (Hourly API request limit exceeded)` ao manter na `ensemble-api` apenas os 2 ensembles sem espelho público por membro (`dwd_icon_global_eps` e `cmc_gem_geps`).

## 2. Fontes de Entrada e Mapeamento Físico

| `fonte_id` | Provedor / Bucket Público | Formato | Membros | Cadência até `168 h` | Variáveis e Conversões |
| --- | --- | --- | --- | --- | --- |
| `ncep_aigefs025` | NOAA AWS Open Data (`s3://noaa-nws-graphcastgfs-pds/EAGLE_ensemble/`) | GRIB2 + `.idx` (HTTP Range, `gribberish`) | `31` (`mem000..mem030`) | `6 h` (`f006..f168`) | `APCP:surface` (`mm` 6 h), `TMP:2 m` (`K - 273,15`), `UGRD/VGRD:10 m` (`hypot * 3,6` km/h) |
| `ncep_gefs025_cape` | NOAA AWS Open Data (`s3://noaa-gefs-pds/`) | GRIB2 + `.idx` (HTTP Range, `gribberish`) | `31` (`gec00`, `gep01..30`) | `3 h` (`f000..f168`) | `CAPE:surface` (`J kg^-1`) |
| `ecmwf_ifs025_ensemble_cape` | ECMWF Open Data GCS (`storage.googleapis.com/ecmwf-open-data`) | GRIB2 + `.index` JSON-lines (HTTP Range, `gribberish`) | `51` (`oper` `fc` + 50 `enfo` `pf`) | `3 h` (`0..144 h`) + `6 h` (`150..168 h`; `06Z`/`18Z` vão até `144 h`) | `mucape` (`J kg^-1`, Most Unstable CAPE) |
| `ukmo_global_ensemble_20km` | Met Office AWS Open Data (`s3://met-office-global-ensemble-model-data`) | NetCDF4/HDF5 (`h5py`) | `18` (`realization 0..17`) | Precipitação `1 h` (`1..132 h`) + `3 h` (`135..168 h`); estado `3 h` (`0..168 h`) | `lwe_thickness_of_precipitation_amount` (`m * 1000`), `air_temperature` (`K - 273,15`), `relative_humidity` (`1 * 100`), `wind_speed` (`m/s * 3,6`), `CAPE_surface` (`J kg^-1`) |

## 3. Particionamento, Alinhamento Temporal e Schema Parquet

- **Destino no R2 privado (`aresta-clima-historico`)**:
  - Picos públicos (`aresta_db`): `v2/previsoes/ensembles/ano=AAAA/mes=MM/dia=DD/{fonte_id}_{AAAAMMDDTHHMMSSZ}.parquet`
  - Pontos privados de calibração (`pontos_calibracao_privados`): `v2/calibracao/previsoes/ensembles/ano=AAAA/mes=MM/dia=DD/{fonte_id}_{AAAAMMDDTHHMMSSZ}.parquet`
- **Ponteiro idempotente**: persistido em `v2/meta/estado_coleta_estendida.json` sob `ponteiros_ensembles_open_data[fonte_id]`.
- **Alinhamento temporal UTC estrito**: todas as colunas temporais (`reference_time_utc`, `created_at_utc`, `valid_time_utc`) usam `Datetime("us", "UTC")`, com `lead_hours` em `Int16`.
- **Schema estatístico canônico (`resumo_ensemble.py`)**:
  - Precipitação (quando presente): `chuva_mm`, `chuva_spread_mm`, `chuva_p10_mm`, `chuva_p25_mm`, `chuva_p50_mm`, `chuva_p75_mm`, `chuva_p90_mm`, `prob_chuva_0p2mm`, `prob_chuva_2mm`, `prob_chuva_10mm` e `chuva_membros_mm` (`List[Float32]` arredondado a `0,1 mm`);
  - Temperatura / Umidade / Vento (quando presentes): `temp_c`, `temp_spread_c`, `temp_p10_c`, `temp_p50_c`, `temp_p90_c`, `umidade_relativa_pct`, `umidade_relativa_spread_pct`, `vento_kmh`, `vento_p90_kmh`;
  - Convecção (quando presente): `cape_media`, `cape_p50`, `cape_p90`, `cape_max`, `prob_cape_500`, `prob_cape_1000`.
- **Valores ausentes**: lacunas legítimas (ex.: variáveis instantâneas a cada `3 h` nas horas intermediárias `1 h` do MOGREPS-G) permanecem como `NaN` (`null`), nunca substituídas por `0.0`.

## 4. Limitações Conhecidas

- O ECMWF Open Data publica `mucape` (*Most Unstable CAPE*) em vez de `CAPE` estritamente de superfície, o que tende a ser mais sensível a convecção elevada; nos ciclos `06Z` e `18Z` o horizonte oficial encerra em `144 h`.
- No MOGREPS-G, a precipitação tem resolução integral (`1 h` até `132 h` e `3 h` de `135 h` a `168 h`), enquanto temperatura, umidade, vento e `CAPE` são coletados a cada `3 h` para manter o volume de download por ciclo abaixo de `9 GB` (~1 min no runner GitHub Actions).
- Este dataset contém exclusivamente previsões brutas/resumidas de ensemble; métricas *out-of-fold* e calibração estatística pertencem às camadas analíticas posteriores.

## 5. Como Reproduzir e Testar

```powershell
uv run pytest src/aresta_pipelines/producao/resumo_ensemble_test.py src/aresta_pipelines/producao/coletor_ensembles_open_data_test.py --cov=aresta_pipelines --cov=tests --cov-report=term-missing
uv run ruff check src scripts tests
```
