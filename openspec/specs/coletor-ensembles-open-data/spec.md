# coletor-ensembles-open-data Specification

## Purpose

Coleta direta, autônoma e idempotente dos ensembles meteorológicos abertos (AWS/GCS) em GRIB2 e NetCDF4/HDF5 para o Data Lake v2 do ecossistema Aresta Climb, garantindo unidades físicas canônicas, schema Parquet UTC e observabilidade no Sentry.

## Requirements

### Requirement: Descoberta autônoma e idempotente de rodadas nos buckets públicos
O sistema DEVE detectar a rodada sinótica (`00Z`, `06Z`, `12Z` ou `18Z` em UTC) mais recente publicada nos buckets públicos de cada fonte (`ncep_aigefs025`, `ncep_gefs025_cape`, `ecmwf_ifs025_ensemble_cape`, `ecmwf_ifs025_ensemble_12z` e `ukmo_global_ensemble_20km`) verificando a existência de um arquivo sentinela via `HTTP HEAD` nas últimas 24 horas em ordem cronológica reversa, pulando imediatamente a coleta quando `init_ts <= ultimo_init_ts` persistido em `v2/meta/estado_coleta_estendida.json`.

#### Scenario: Rodada nova detectada e publicada em partição UTC canônica
- **GIVEN** que `ultimo_init_ts` está atrasado em relação à rodada `12Z` recém-publicada no bucket público
- **WHEN** o coletor verifica os arquivos sentinela das últimas 24 horas
- **THEN** o coletor identifica `init_ts` da rodada `12Z`, baixa exclusivamente as variáveis/faixas configuradas, grava os Parquets sob `v2/previsoes/ensembles/ano=AAAA/mes=MM/dia=DD/{fonte_id}_{AAAAMMDDTHHMMSSZ}.parquet` (público) e `v2/calibracao/previsoes/ensembles/ano=AAAA/mes=MM/dia=DD/{fonte_id}_{AAAAMMDDTHHMMSSZ}.parquet` (calibração) e avança `ponteiros_ensembles_open_data[fonte_id]`

#### Scenario: Rodada já coletada é ignorada sem baixar dados
- **GIVEN** que `ultimo_init_ts` é igual ou maior que `init_ts` da rodada mais recente no bucket
- **WHEN** o coletor é executado novamente
- **THEN** retorna `status = "sem_rodada_nova"` sem baixar payloads GRIB2 ou NetCDF4 e sem sobrescrever objetos no R2

#### Scenario: Nenhuma rodada completa disponível na janela de 24 horas
- **GIVEN** que todos os `HEAD` sentinela retornam `HTTP 404`
- **WHEN** o coletor tenta descobrir a rodada ativa
- **THEN** retorna `status = "rodada_indisponivel"` sem lançar exceção espúria nem alterar o ponteiro persistido

### Requirement: Extração seletiva por HTTP Range de GRIB2 (AIGEFS, GEFS CAPE e ECMWF MUCAPE)
O sistema DEVE ler os índices textuais (`.idx` estilo NOAA ou `.index` JSON-lines do ECMWF), selecionar exclusivamente os offsets das variáveis-alvo, requisitar os intervalos de bytes via cabeçalho `Range`, decodificar as mensagens em memória com `gribberish` e mapear as células de produção a partir das coordenadas reais retornadas por `meta.latlng()` (normalizando longitudes `> 180` para `[-180, 180]`).

#### Scenario: Coleta de NOAA AIGEFS (31 membros, 6 h) com conversão física exata
- **GIVEN** arquivos `.grib2` e `.idx` de `mem000..mem030` contendo `UGRD:10 m above ground`, `VGRD:10 m above ground`, `TMP:2 m above ground` e `APCP:surface`
- **WHEN** o coletor processa a rodada de `ncep_aigefs025`
- **THEN** converte `TMP` de Kelvin para Celsius (`K - 273,15`), calcula velocidade do vento em `km/h` (`hypot(u, v) * 3,6`), preserva `APCP` em `mm` (`kg m^-2`) com lista `chuva_membros_mm` arredondada a `0,1 mm`, e gera quantis/probabilidades no schema Parquet canônico com timestamps `Datetime("us", "UTC")`

#### Scenario: Coleta de NOAA GEFS CAPE (31 membros) e ECMWF IFS-ENS MUCAPE (51 membros)
- **GIVEN** arquivos `.idx` do GEFS (`gec00` + `gep01..gep30` com `CAPE:surface`) e arquivos `.index` do ECMWF GCS (`oper` `fc` + `enfo` `pf` `1..50` com `param = "mucape"`)
- **WHEN** o coletor processa `ncep_gefs025_cape` e `ecmwf_ifs025_ensemble_cape`
- **THEN** extrai todos os membros disponíveis via `HTTP Range`, gera `cape_media`, `cape_p50`, `cape_p90`, `cape_max`, `prob_cape_500` e `prob_cape_1000` em `Float32`, e tolera `HTTP 404` legítimo em passos além do horizonte de ciclos curtos (`06Z`/`18Z` do ECMWF em `144 h`)

### Requirement: Extração de NetCDF4/HDF5 do Met Office MOGREPS-G (18 membros)
O sistema DEVE coletar os arquivos NetCDF4/HDF5 do `ukmo_global_ensemble_20km` em memória via `h5py` extraindo apenas os índices `(y, x)` das células deduplicadas no eixo espacial real (`latitude`, `longitude`) e convertendo integralmente as unidades físicas: precipitação `m -> mm` (`× 1000`, cobrindo `PT01H` de `1..132 h` e `PT03H` de `135..168 h` sem perda de acumulados), temperatura `K -> °C` (`- 273,15`), umidade relativa fração `1 -> %` (`× 100`), vento `m s^-1 -> km/h` (`× 3,6`) e `CAPE_surface` (`J kg^-1`).

#### Scenario: Unidades físicas e alinhamento temporal multi-cadência do MOGREPS-G
- **GIVEN** arquivos NetCDF4 válidos de precipitação (`PT01H` e `PT03H`) e estado instantâneo (`3 h`) com dimensão `(18, ny, nx)`
- **WHEN** o coletor processa a rodada do `ukmo_global_ensemble_20km`
- **THEN** unifica a linha temporal `valid_time_utc` em UTC (`Datetime("us", "UTC")`), preenche variáveis de estado com `NaN` nas horas intermediárias onde apenas `precipitation_accumulation-PT01H` está presente, e grava membros brutos de chuva + quantis/probabilidades no schema Parquet canônico

### Requirement: Schema Parquet canônico, redução da cota `ensemble-api`, observabilidade Sentry e Ficha Técnica
Todos os Parquets gravados pelo coletor Open Data DEVEM respeitar integralmente o schema canônico em UTC (`reference_time_utc`, `created_at_utc`, `valid_time_utc`, `lead_hours`, `celula_id`, `latitude`, `longitude` + métricas de chuva, temperatura, umidade, vento e `CAPE`), remover os 4 modelos migrados de `MODELOS_ENSEMBLE_API` (deixando apenas `dwd_icon_global_eps` e `cmc_gem_geps`), reportar falhas ao Sentry com contexto `open_data_ensemble:{fonte_id}` e possuir Ficha Técnica em `docs/fichas_tecnicas/ensembles_open_data_v1.md`.

#### Scenario: Orquestrador isola falhas por fonte Open Data e reporta ao Sentry
- **GIVEN** que uma das fontes Open Data sofre erro HTTP 500 definitivo durante o ciclo de produção
- **WHEN** `executar_ciclo_producao` executa todas as etapas
- **THEN** a falha é registrada em `resumo["erros"]` com contexto `open_data_ensemble:{fonte_id}`, enviada via `relatar_erro_sentry`, e as demais fontes concluem e persistem seus ponteiros normalmente no R2
