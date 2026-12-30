# Design Técnico: Coletores Diretos de Ensembles Open Data (AWS e GCS)

## Arquitetura e Fluxo de Dados

```mermaid
flowchart TD
    ORQ["Orquestrador de Produção (30 min)"] --> DESC["Descoberta de Rodada via HEAD Sentinela (24h)"]
    DESC -->|"init_ts <= ponteiro"| PULA["Pular sem download"]
    DESC -->|"rodada nova"| ROTA{"Tipo de Fonte Open Data"}
    ROTA -->|"GRIB2 + .idx (NOAA)"| AIGEFS["AIGEFS 31 m. (s3://noaa-nws-graphcastgfs-pds)"]
    ROTA -->|"GRIB2 + .idx (NOAA)"| GEFS["GEFS CAPE 31 m. (s3://noaa-gefs-pds)"]
    ROTA -->|"GRIB2 + .index (ECMWF)"| ECMWF["ECMWF MUCAPE 51 m. (storage.googleapis.com/ecmwf-open-data)"]
    ROTA -->|"NetCDF4 HDF5 (Met Office)"| UKMO["MOGREPS-G 18 m. (s3://met-office-global-ensemble-model-data)"]
    AIGEFS --> RES["resumo_ensemble.py (Membros Brutos + Quantis + Probabilidades)"]
    GEFS --> RES
    ECMWF --> RES
    UKMO --> RES
    RES --> R2PUB["R2 v2/previsoes/ensembles/"]
    RES --> R2CAL["R2 v2/calibracao/previsoes/ensembles/"]
    ORQ -->|"Exceção isolada"| SENTRY["Sentry (open_data_ensemble:fonte_id)"]
```

## Módulos e Responsabilidades

| Módulo | Responsabilidade | Dependências Externas |
| --- | --- | --- |
| `src/aresta_pipelines/producao/resumo_ensemble.py` | Cálculo vetorial de quantis, médias, spreads, probabilidades por limiar e serialização de DataFrame Parquet canônico para matrizes `(M, T, C)` | `numpy`, `polars` |
| `src/aresta_pipelines/producao/coletor_ensembles_open_data.py` | Descoberta de rodadas via `HEAD` sentinela, leitura seletiva HTTP Range de GRIB2 (`.idx`/`.index` + `gribberish`) e leitura em memória de NetCDF4 (`h5py`) para as 4 fontes | `httpx`, `gribberish`, `h5py`, `numpy` |
| `src/aresta_pipelines/producao/coletor_ensemble_api.py` | Reduzido para apenas `dwd_icon_global_eps` e `cmc_gem_geps`; reutiliza `resumo_ensemble.py` | `httpx` |
| `src/aresta_pipelines/producao/orquestrador_producao.py` | Orquestração dos coletores Open Data sob `incluir_ensembles_open_data` e persistência de `ponteiros_ensembles_open_data` no R2 | `InterfaceClienteR2`, `relatar_erro_sentry` |
| `src/aresta_pipelines/fakes/servidor_http_fake.py` | Geradores binários determinísticos reais de GRIB2 (reutilizando `gerar_grib2_inpe_merge_bytes`) e NetCDF4 MOGREPS-G (`gerar_netcdf_mogreps_bytes`) | `h5py`, `struct` |

## Detalhes de Protocolo e Conversão Física

| Fonte (`fonte_id`) | Bucket / Base URL | Membros | Passos até `168 h` | Variáveis e Conversões |
| --- | --- | --- | --- | --- |
| `ncep_aigefs025` | `https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com` | `mem000..mem030` (`31`) | `6 h` (`f006..f168`, `28` passos) | `APCP:surface` (`mm` 6 h), `TMP:2 m` (`K - 273,15`), `UGRD/VGRD:10 m` (`hypot * 3,6` km/h) |
| `ncep_gefs025_cape` | `https://noaa-gefs-pds.s3.amazonaws.com` | `gec00`, `gep01..gep30` (`31`) | `3 h` (`f000..f168`, `57` passos) | `CAPE:surface` (`J kg^-1`) |
| `ecmwf_ifs025_ensemble_cape` | `https://storage.googleapis.com/ecmwf-open-data` | `oper` `fc` + `enfo` `pf` `1..50` (`51`) | `3 h` (`0..144 h`) + `6 h` (`150..168 h`, `53` passos) | `param = "mucape"` (`J kg^-1`, `06Z`/`18Z` encerram em `144 h`) |
| `ukmo_global_ensemble_20km` | `https://met-office-global-ensemble-model-data.s3.eu-west-2.amazonaws.com` | `realization 0..17` (`18`) | Precipitação `PT01H` (`1..132 h`) + `PT03H` (`135..168 h`); estado `3 h` (`0..168 h`) | `lwe_thickness_of_precipitation_amount` (`m * 1000`), `air_temperature` (`K - 273,15`), `relative_humidity` (`1 * 100`), `wind_speed` (`m/s * 3,6`), `CAPE_surface` (`J kg^-1`) |

## Decisões de Engenharia e Tradeoffs

1. **ECMWF via GCS (`storage.googleapis.com/ecmwf-open-data`) em vez de S3 AWS**: testes empíricos mostraram `HTTP 503 SlowDown` em rajadas anônimas no bucket S3 da AWS, enquanto o espelho oficial do ECMWF no Google Cloud Storage respondeu `HTTP 200` com latência estável e exatamente o mesmo formato `.index` + `.grib2`.
2. **Download paralelo completo em memória no MOGREPS-G em vez de busca B-tree HDF5 por Range**: testes empíricos mostraram que percorrer o B-tree HDF5 exige ~42 round-trips HTTP sequenciais (~38 s/arquivo em RTT intercontinental), enquanto o download paralelo direto (`asyncio.Semaphore(16)`) seguido de fatiamento imediato em `(18, n_celulas)` e descarte dos bytes brutos processa a rodada inteira em ~45 s no runner `ubuntu-latest` sem travar em latência RTT e mantendo pico de RAM < 700 MB.
3. **Coalescência de faixas contíguas no AIGEFS**: no arquivo `aigefs.t{HH}z.sfc.f{FFF}.grib2`, `UGRD`, `VGRD` e `TMP` são contíguos no início do arquivo e `APCP` é a última mensagem — buscar em apenas 2 requisições `Range` (pulando `PRMSL` e `PRES`) economiza ~40% de banda e metade das conexões HTTP.
4. **Testabilidade sem mocks**: todos os testes usam `ServidorHttpFake` (HTTP/Range real em `127.0.0.1`), `ClienteR2Fake` e arquivos GRIB2/NetCDF4 reais construídos em memória.
5. **Observabilidade Fail-Fast**: qualquer falha irrecuperável após retries lança exceção capturada isoladamente por fonte em `executar_ciclo_producao`, enviada ao Sentry com contexto `open_data_ensemble:{fonte_id}` e fazendo o workflow encerrar com `exit 1` para acionar alerta automático.
6. **Nota sobre vazamento espacial**: este coletor realiza exclusivamente ingestão de previsões brutas/estatísticas de ensemble no Data Lake v2; não treina nem avalia modelos estatísticos (a validação 5-Fold espacial `0,5°` permanece na camada analítica).
