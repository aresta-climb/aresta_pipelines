# Aresta Pipelines — Avaliação Histórica de Modelos Meteorológicos

Pipelines locais em Python (licença **MPL-2.0**, repositório público) para baixar, armazenar em **Parquet comprimido (`zstd`)** e avaliar a qualidade histórica de todos os modelos de previsão meteorológica relevantes para o **Aresta Climb** antes da evolução do pipeline de produção e da calibração dos pesos do consenso de chuva e secagem de rocha.

> **Privacidade e versionamento:** Toda a pasta `dados/` (Parquet, ZIPs, CSVs brutos, cadastros e relatórios locais) é ignorada no `.gitignore` e **nunca** é enviada ao GitHub. Já os **`5` modelos ONNX de produção** (`1,52 MB` no total, treinados exclusivamente sobre estações e picos públicos) são versionados diretamente em [`modelos/`](modelos/) e auditados em CPU no CI (`tests/validador_modelos_onnx_test.py`). Registros privados do tipo `residencia_camera` jamais são consultados, logados ou versionados.

## Engenharia e Governança

Este repositório segue integralmente o [AGENTS.md](AGENTS.md):
- Todo o código, testes, especificações OpenSpec e fichas técnicas em **português brasileiro**.
- **Cabeçalhos SPDX `MPL-2.0` obrigatórios** em todos os `.py`, `.yml`, `.yaml` e `.toml` (auditado por `tests/validador_cabecalhos_spdx_test.py`).
- **Espelhamento 1:1** (`modulo.py` ↔ `modulo_test.py`) em `src/aresta_pipelines/` e `tests/`.
- **100% de cobertura comportamental** exigida em `pyproject.toml` (`pytest --cov=aresta_pipelines --cov=tests --cov-fail-under=100`).
- **Proibição de mocks** (`unittest.mock`, `MagicMock`, `patch`, `monkeypatch` mutável) e de `except` genéricos silenciosos (auditado por AST em `tests/governanca_testes_test.py`), utilizando bibliotecas de **Fakes determinísticos** (`src/aresta_pipelines/fakes/`) testadas em `*_fake_test.py`.
- **OpenSpec (`openspec/`)**: toda nova camada de dataset ou modelo é especificada antes da implementação e documentada por **Fichas Técnicas em Markdown** legíveis por humanos co-locadas junto aos módulos em `src/aresta_pipelines/` (e replicadas em [`modelos/`](modelos/) e `dados/`), além do guia arquitetural da família ONNX ([`arquitetura_mlp_multihead_onnx.md`](src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md)).
- **Observabilidade no Sentry**: todas as falhas de produção e CLI são reportadas ao projeto Sentry `aresta_pipelines` (`SENTRY_DSN`), roteadas automaticamente para Issues neste repositório pelo `aresta-alertas-worker`.

## Fontes de Dados do Recorte A (`2026-09-01` a `2026-12-27`)

| Fonte | Escopo Espacial / Temporal | Custo | Coletor |
| --- | --- | --- | --- |
| **Open-Meteo AWS Open Data** (`s3://openmeteo/data_run/`) | Todos os **15 modelos atmosféricos globais de superfície** cobrindo o Brasil (`ecmwf_ifs`, `ecmwf_ifs025`, `ecmwf_aifs025_single`, `ncep_gfs013`, `ncep_gfs025`, `ncep_aigfs025`, `ncep_hgefs025_ensemble_mean`, `ukmo_global_deterministic_10km`, `cmc_gem_gdps_15km`, `dwd_icon`, `dwd_icon_global_native`, `dwd_aicon_global_native`, `meteofrance_arpege_world025`, `jma_gsm`, `cma_grapes_global`) | \$0,00 | `coletores/open_meteo_s3.py` |
| **INMET 2026** (`2026.zip`) | Estações automáticas operantes no Recorte A (horário) | \$0,00 | `coletores/inmet.py` |
| **PARDIG-NRT** (Google DeepMind Zarr v3) | Recorte Brasil inteiro (`lat -34..+5,5`, `lon -74..-34,5`), 15 min esparso | \$0,00 | `coletores/pardig_nrt.py` |
| **WeatherNext 3** (Google DeepMind GCS Zarr v3 `res_0p1`) | `168 h` (7 dias) nas rodadas `00/06/12/18Z` + `48 h` nas 20 rodadas horárias intermediárias | \$0,00 | `coletores/weathernext3_gcs.py` |
| **Dynamical.org Ensembles & Det.** (Icechunk/Zarr v3) | `ecmwf_ifs_ens` (`51` m.), `ecmwf_aifs_ens` (`51` m. IA, `4×/dia`), `noaa_gefs` (`31` m.) nos 4 meses + complemento set (`09-01..24`) de `noaa_gfs` e `ecmwf_aifs_single` | \$0,00 | `coletores/dynamical_zarr.py` |
| **NASA IMERG Late + UCSB CHIRPS** (Dynamical.org Icechunk) | Observações de chuva por satélite no Brasil inteiro (`0,10°` 30 min + `0,05°` diário) para cross-validação de pluviômetros | \$0,00 | `coletores/dynamical_zarr.py` |
| **Open-Meteo Convectivo / Raios** | `cape`, `convective_inhibition`, `lifted_index`, `convective_cloud_base/top` e `weather_code` (WMO 95/96/99) nos 8 modelos globais que os publicam | \$0,00 | `coletores/open_meteo_s3.py` |
| **NOAA GOES-19 GLM** (Raios reais, NetCDF4) | Todos os flashes de raios reais no Brasil inteiro (`20 s`, `lat/lon`, energia, área + grade horária `0,10°`) via `s3://noaa-goes19` | \$0,00 | `coletores/goes19_glm.py` |
| **CPTEC / INPE MERGE** (GRIB2 via `gribberish` Rust) | Chuva horária fundida satélite GPM + pluviômetros América do Sul (`0,10°`, Brasil inteiro, 118 dias) | \$0,00 | `coletores/inpe_merge.py` |
| **CEMADEN histórico** | CSVs ou ZIPs baixados manualmente pelo portal oficial (com CAPTCHA) | \$0,00 | `coletores/cemaden_csv.py` |

## Estrutura do Projeto

- `src/aresta_pipelines/`:
  - `configuracao.py`: constantes do Recorte A, catálogo dos 15 modelos Open-Meteo e caminhos locais.
  - `malha/`: montagem da malha espacial deduplicada (32 picos públicos + estações operantes INMET e CEMADEN) e mapeadores de grade nativa (WGS 84 regular, ECMWF O1280 Reduced Gaussian, DWD ICON/AICON icosaédrica).
  - `coletores/`: coletores idempotentes e retomáveis em Parquet (`zstd`), além de `weathernext3_bq.py` para auditoria `dryRun` do BigQuery.
  - `auditoria/`: inventário e validação de sanidade física via **DuckDB** (`resumo_base.py`).
  - `orquestrador.py`: execução do piloto de 1 dia e do download completo retomável na ordem priorizada por retenção (`Open-Meteo` dos dias mais antigos aos mais novos → `INMET`/`CEMADEN` → `PARDIG-NRT` → `WeatherNext 3`).
  - `modelos_onnx/`: núcleo compartilhado `opset 17` (`nucleo_mlp_onnx.py`) da família unificada **`MLP Multi-Head ONNX`** (máscara `IsNaN`, âncoras dinâmicas ponderadas por precisão, blocos residuais, inferência CPU `onnxruntime`, auditoria fail-fast e CV 5-Fold Espaço-Temporal `±2 d`) + guia arquitetural humano co-locado ([`arquitetura_mlp_multihead_onnx.md`](src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md)).
  - `observacoes/`: limpeza QC de pluviômetros (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`), calibração satelital (`inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`), fusão areal unificada v2 (`combinado_areal_0p10_v2` via `MLP Residual Multi-Head ONNX`, zero `XGBoost`), krigagem residual (`combinado_hibrido_v2`), `raios_glm_horario_v1` (todos os alvos públicos `INMET + CEMADEN + picos`) e fichas técnicas co-locadas (`*.md`).
  - `consenso/`: consenso unificado 7d de **Secagem** (`consenso_secagem_v1_mlp_onnx.onnx`, `220,5 KB`, `T/Td/UR/Vento/Rad/VPD` + lapse-rate dinâmico) e **Chuva** (`consenso_chuva_6h_v1_mlp_onnx.onnx`, `313,2 KB`; `consenso_chuva_24h_v1_mlp_onnx.onnx`, `295,3 KB`) sobre os `12` pilares canônicos com resiliência nativa a `WeatherNext 3 = NaN` e fichas técnicas co-locadas (`*.md`).
  - `raios/`: previsão probabilística multi-modelo de raios até 7 dias (`6–168 h` em turnos BRT + dia inteiro `06h–18h`) via **`MLP Wide & Deep Multi-Head ONNX v2`** (`403,2 KB`, `96` entradas puras dos `12` pilares canônicos + `ifs025` CAPE com resiliência nativa a `WeatherNext 3 = NaN` e `0` violações de inclusão), classificador calibrado de UX (4 níveis + *alpine start*) e ficha técnica co-locada (`mlp_raios_multihead_7d_v2.md`).
  - `fakes/`: servidor HTTP/Range determinístico e cliente BigQuery fake usados apenas em testes.
- `scripts/`:
  - `piloto_recorte_a.py`: teste-piloto de 1 dia em todas as fontes + validação DuckDB.
  - `validar_piloto.py`: audita os Parquets já gravados no piloto via DuckDB.
  - `baixar_recorte_a.py`: download completo retomável do Recorte A.
- `modelos/` (**versionado no Git — `1,52 MB` total, auditado em CPU no CI**):
  - `catalogo_modelos.json` e `README.md`: inventário oficial com hashes `SHA-256` e contratos de entrada/saída;
  - `golden_set_v2/combinado_areal_v2_mlp_onnx.onnx` (`287,3 KB`) + manifesto + Ficha Técnica + guia ONNX;
  - `consenso_v1/{consenso_secagem_v1,consenso_chuva_6h_v1,consenso_chuva_24h_v1}_mlp_onnx.onnx` (`829,1 KB` total) + manifestos + Fichas Técnicas + guia ONNX;
  - `previsao_raios_v2/mlp_raios_multihead_7d_v2.onnx` (`403,2 KB`) + manifesto + métricas 5-Fold + Ficha Técnica + guia ONNX.
- `dados/` (**local apenas — ignorado no Git**):
  - `brutos/{inmet,cemaden_manual,catalogos,grades_estaticas}/`
  - `parquet/{malha,observacoes,previsoes}/`
  - `piloto/`, `estado/`, `relatorios/`

## Como Executar

```powershell
# Instalar dependências
uv sync

# Rodar toda a suíte comportamental (exige 100% de cobertura) e lint
uv run pytest --cov=aresta_pipelines --cov-report=term-missing
uv run ruff check src scripts

# Executar teste-piloto de 1 dia em todas as fontes e validar com DuckDB
uv run python scripts/piloto_recorte_a.py

# Executar (ou retomar) o download completo do Recorte A
uv run python scripts/baixar_recorte_a.py
```

### Ordem e Flags do Download Completo

O `scripts/baixar_recorte_a.py` é 100% idempotente e retomável (arquivos já gravados são pulados automaticamente):

```powershell
# Baixar tudo na ordem padrão (Open-Meteo mais antigo primeiro -> INMET -> CEMADEN -> PARDIG -> WeatherNext 3)
uv run python scripts/baixar_recorte_a.py

# Ou selecionar fontes específicas
uv run python scripts/baixar_recorte_a.py --fontes open_meteo
uv run python scripts/baixar_recorte_a.py --fontes inmet cemaden pardig weathernext
```

## Download Manual do CEMADEN (CAPTCHA)

O portal oficial do CEMADEN possui CAPTCHA e **nunca** deve ser automatizado:
- Portal oficial: `https://mapainterativo.cemaden.gov.br/` (menu **Download de Dados Pluviométricos** → selecionar UF e Mês/Ano em UTC).

Salve os arquivos `.csv` ou `.zip` baixados manualmente em:

`dados/brutos/cemaden_manual/`

Ao rodar `uv run python scripts/baixar_recorte_a.py --fontes cemaden`, o ingestor detecta automaticamente delimitador, codificação, UF e datas e grava Parquets particionados em `dados/parquet/observacoes/cemaden/`.

## Coleta Contínua em Produção (GitHub Actions → R2 v2 → Google Drive D-2)

O módulo `src/aresta_pipelines/producao/` alimenta continuamente o bucket privado **Cloudflare R2 (`aresta-clima-historico`)** sob `v2/...`, integrando-se automaticamente ao backup diário `.tar` POSIX `ustar` no Google Drive (`D-2`) e expurgo no R2 (`D-14`) mantidos no `aresta_backend`:

- [`.github/workflows/coletar-datalake-estendido.yml`](.github/workflows/coletar-datalake-estendido.yml) (`*/30` min):
  - **`s3://openmeteo/data/`** (`$0,00`, zero 429): 14 determinísticos ativos + índices convectivos (`CAPE`/`CIN`/`LI`/`weather_code`) + `precipitation_probability` de 8 ensembles + média/spread completos de `AIGEFS`/`HGEFS`;
  - **`ensemble-api`** (via proxy `open-meteo-proxy.arestaclimb.com/v1/ensemble` em micro-lotes espaçados): apenas os 2 ensembles sem espelho público por membro (`dwd_icon_global_eps` 40 m. e `cmc_gem_geps` 21 m.), ficando abaixo de 45% das cotas horária e diária da API gratuita;
  - **Ensembles Open Data diretos** (`$0,00`, zero 429 — [`docs/fichas_tecnicas/ensembles_open_data_v1.md`](docs/fichas_tecnicas/ensembles_open_data_v1.md)): `ncep_aigefs025` (31 m. AWS), `ncep_gefs025_cape` (31 m. AWS), `ecmwf_ifs025_ensemble_cape` (51 m. `mucape` ECMWF GCS) e `ukmo_global_ensemble_20km` (18 m. MOGREPS-G AWS NetCDF4);
  - **Dynamical.org Icechunk** (`$0,00`): `ecmwf_ifs_ens` (51 m.), `ecmwf_aifs_ens` (51 m. IA), `noaa_gefs` (31 m.) e `NASA GPM IMERG Late` (30 min);
  - **Observações em grade:** `NOAA GOES-19 GLM` (raios reais) e `CPTEC/INPE MERGE` (chuva horária via `gribberish`).
- [`.github/workflows/sincronizar-chirps-datalake.yml`](.github/workflows/sincronizar-chirps-datalake.yml) (`08:00 UTC` diário): sincroniza o **UCSB CHIRPS Preliminary** gravando no R2 se o dia ainda estiver aberto (`< D-2`) ou realizando **append POSIX `ustar`** no `observacoes_AAAA-MM-DD.tar` no Google Drive com atualização atômica de `indice_AAAA-MM-DD.json` (Drive + R2).
- [`.github/workflows/coletar-goes19-abi.yml`](.github/workflows/coletar-goes19-abi.yml) (`*/30` min em `:08` e `:38` UTC): coleta **NOAA GOES-19 ABI** (`C13` infravermelho `2 km / 10 min` com vizinhanças `15/25 km` e taxa de resfriamento para nowcasting + `ACHAF` altura de topo `10 km` + `DSRF` radiação solar `2 km` no período diurno `09:00–22:59 UTC`), isolando `v2/observacoes/goes19_abi/` e `v2/calibracao/observacoes/goes19_abi/`.
- [`.github/workflows/coletar-cptec-modelos.yml`](.github/workflows/coletar-cptec-modelos.yml) (`07:30/08:30/18:30/19:30 UTC`): coleta **CPTEC/INPE WRF 7 km** (`00Z`, `0..168 h`, via `.ctl`+`.idx` GrADS + HTTP `Range` + `gribberish`) e **CPTEC/INPE MONAN 10 km** (`00Z` `0..168 h` / `12Z` `0..120 h`, 16 variáveis de superfície e índices convectivos via HTTP `Range` sub-chunk HDF5 com redução de `99,4%`), gravando em `v2/previsoes/cptec/` e `v2/calibracao/previsoes/cptec/`.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml): exige **100% de cobertura comportamental** (`pytest --cov`) e `ruff` limpo em todo push/PR.

### Secrets do GitHub Actions (`aresta-climb/aresta_pipelines`)

| Secret | Uso |
| --- | --- |
| `R2_DINAMICO_ACCOUNT_ID`, `R2_DINAMICO_ACCESS_KEY_ID`, `R2_DINAMICO_SECRET_ACCESS_KEY`, `R2_BUCKET_HISTORICO` | Escrita no bucket privado `aresta-clima-historico` (`v2/...` e `v2/meta/estado_coleta_estendida.json`) |
| `SUPABASE_URL`, `SUPABASE_SECRET_KEY` | Leitura em runtime de `pontos_calibracao_privados` via chave secreta moderna (`sb_secret_*` no header `apikey`, isolados sob `v2/calibracao/`, nunca em código/logs) |
| `OPEN_METEO_ENSEMBLE_PROXY_URL`, `OPEN_METEO_PROXY_TOKEN`, `OPEN_METEO_PROXY_CF_ACCESS_CLIENT_ID`, `OPEN_METEO_PROXY_CF_ACCESS_CLIENT_SECRET` | Rota `https://open-meteo-proxy.arestaclimb.com/v1/ensemble` na `vm-servicos` (Cloudflare Access Zero Trust + Bearer) |
| `GOOGLE_DRIVE_CLIENT_ID`, `GOOGLE_DRIVE_CLIENT_SECRET`, `GOOGLE_DRIVE_REFRESH_TOKEN`, `GOOGLE_DRIVE_PASTA_RAIZ_ID` | Append POSIX `ustar` do CHIRPS nos `.tar` diários já fechados (`>= D-2`) |
| `SENTRY_DSN` | Reporte Fail-Fast de falhas por fonte |
