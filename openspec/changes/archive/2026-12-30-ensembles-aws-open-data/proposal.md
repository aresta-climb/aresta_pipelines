# Proposta: Migração de Ensembles para Buckets Públicos (AWS Open Data e ECMWF Open Data)

## Por quê

A coleta contínua de produção (`coletar-datalake-estendido.yml`) consome o plano gratuito do Open-Meteo (`ensemble-api.open-meteo.com`) compartilhando o mesmo IP de saída (`waha-alertas-aresta`) com o `aresta_backend` (`600` chamadas ponderadas/minuto, `5.000`/hora, `10.000`/dia). Mesmo com cadenciamento adaptativo abaixo de `420`/min (PR `#9`) e remoção de `google_weathernext2_ensemble` (PR `#16`), manter 6 ensembles pesados (`18–51` membros × `~190` células) na `ensemble-api` excede o limite horário de `5.000` chamadas ponderadas e dispara `HTTP 429 (Hourly API request limit exceeded)`.

Quatro desses seis modelos já possuem distribuição oficial gratuita, aberta e sem limite de taxa por IP em buckets públicos de nuvem:
- **NOAA AIGEFS (`ncep_aigefs025`, 31 membros)** em `s3://noaa-nws-graphcastgfs-pds/EAGLE_ensemble/` (GRIB2 + `.idx`, HTTP Range);
- **NOAA GEFS CAPE (`ncep_gefs025_cape`, 31 membros)** em `s3://noaa-gefs-pds/` (GRIB2 + `.idx`, HTTP Range);
- **ECMWF IFS-ENS MUCAPE (`ecmwf_ifs025_ensemble_cape`, 51 membros: `oper` + 50 `enfo` perturbados)** em `https://storage.googleapis.com/ecmwf-open-data/` (GRIB2 + `.index` JSON-lines, HTTP Range);
- **UKMO MOGREPS-G (`ukmo_global_ensemble_20km`, 18 membros)** em `s3://met-office-global-ensemble-model-data/global-ensemble/` (NetCDF4/HDF5 lido em memória via `h5py`).

Migrando esses 4 modelos para acesso direto aos buckets públicos (`\$0,00`, zero cota Open-Meteo), permanecem na `ensemble-api` apenas **2 modelos** (`dwd_icon_global_eps` e `cmc_gem_geps`), reduzindo o consumo de pico horário para `~2.200` chamadas/hora (< 45% do teto) e diário para `~4.400` chamadas/dia (< 45% do teto).

## O que muda

- **Biblioteca compartilhada de resumo estatístico (`src/aresta_pipelines/producao/resumo_ensemble.py`)**: centraliza a geração do DataFrame Parquet canônico de ensembles (membros brutos de precipitação arredondados a `0,1 mm`, quantis `p10..p90`, probabilidades `0,2/2/10 mm`, quantis térmicos/umidade/vento e estatísticas de `CAPE` `media/p50/p90/max/prob_500/prob_1000`), reutilizada tanto pelo coletor `ensemble-api` quanto pelo novo coletor Open Data.
- **Novo coletor direto de ensembles Open Data (`src/aresta_pipelines/producao/coletor_ensembles_open_data.py`)**:
  - Descoberta autônoma da rodada mais recente (`00/06/12/18Z`) via `HEAD` de arquivo sentinela nos próprios buckets (sem depender de `static/meta.json` do Open-Meteo S3);
  - Extração seletiva por `HTTP Range` para `ncep_aigefs025`, `ncep_gefs025_cape` e `ecmwf_ifs025_ensemble_cape` com decodificação Rust via `gribberish`;
  - Extração em memória via `h5py` para `ukmo_global_ensemble_20km` com precipitação integral (`PT01H` até `132 h` + `PT03H` até `168 h`) e estado instantâneo a cada `3 h`;
  - Mapeamento espacial direto a partir dos metadados de grade de cada arquivo (compatível com longitudes `[0, 360)` da NOAA e `[-180, 180)` do ECMWF/Met Office), publicando sob o **mesmo layout R2 v2** (`v2/previsoes/ensembles/...` e `v2/calibracao/previsoes/ensembles/...`) para compatibilidade integral com o arquivamento D-2 `.tar` no Google Drive.
- **Redução do catálogo `MODELOS_ENSEMBLE_API`**: remoção das 4 fontes migradas em `src/aresta_pipelines/producao/coletor_ensemble_api.py`, mantendo apenas `dwd_icon_global_eps` e `cmc_gem_geps`.
- **Integração no orquestrador e CLI**: inclusão da etapa `incluir_ensembles_open_data` e ponteiros `ponteiros_ensembles_open_data` em `v2/meta/estado_coleta_estendida.json`, com isolamento de falhas por fonte e reporte obrigatório no Sentry (`open_data_ensemble:{fonte_id}`).
- **Ficha Técnica e Documentação**: criação de `docs/fichas_tecnicas/ensembles_open_data_v1.md` e atualização do `README.md`.

## Escopo e aderência ao `AGENTS.md`

- **Dentro de escopo**: código, testes TDD com `100%` de cobertura comportamental (`pytest --cov=aresta_pipelines --cov=tests --cov-fail-under=100`), geradores determinísticos reais de GRIB2 e NetCDF4 em `servidor_http_fake.py`, cabeçalhos SPDX `MPL-2.0`, isolamento total de `*_fake.py`, e Ficha Técnica em PT-BR.
- **Fora de escopo**: alterações em `aresta_backend`, mudança de cron no Cloudflare Workers ou remoção de chamadas do `aresta_backend` para picos públicos (tratadas em decisão separada).

## Capacidades

### New Capabilities
- `coletor-ensembles-open-data`: Coleta incremental direta de ensembles globais e `CAPE` membro a membro nos buckets públicos AWS Open Data (NOAA AIGEFS, NOAA GEFS, Met Office MOGREPS-G) e ECMWF Open Data (GCS), gravando Parquets canônicos no R2 privado v2.

## Impacto

- `src/aresta_pipelines/producao/resumo_ensemble.py` (+ `_test.py`)
- `src/aresta_pipelines/producao/coletor_ensembles_open_data.py` (+ `_test.py`)
- `src/aresta_pipelines/producao/coletor_ensemble_api.py` (+ `_test.py`)
- `src/aresta_pipelines/producao/orquestrador_producao.py` (+ `_test.py`)
- `src/aresta_pipelines/fakes/servidor_http_fake.py` (+ `_test.py`)
- `scripts/coletar_datalake_producao.py`
- `docs/fichas_tecnicas/ensembles_open_data_v1.md` e `README.md`
