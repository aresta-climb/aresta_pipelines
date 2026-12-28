# Aresta Pipelines — Avaliação Histórica de Modelos Meteorológicos

Pipelines locais em Python (licença **MPL-2.0**, repositório público) para baixar, armazenar em **Parquet comprimido (`zstd`)** e avaliar a qualidade histórica de todos os modelos de previsão meteorológica relevantes para o **Aresta Climb** antes da evolução do pipeline de produção e da calibração dos pesos do consenso de chuva e secagem de rocha.

> **Privacidade e versionamento:** Toda a pasta `dados/` (Parquet, ZIPs, CSVs brutos, cadastros e relatórios locais) é ignorada no `.gitignore` e **nunca** é enviada ao GitHub. Registros privados do tipo `residencia_camera` jamais são consultados, logados ou versionados.

## Engenharia e Governança

Este repositório segue integralmente o [AGENTS.md](AGENTS.md):
- Todo o código, testes e documentação em **português brasileiro** (com cabeçalhos SPDX MPL-2.0).
- **Espelhamento 1:1** (`modulo.py` ↔ `modulo_test.py`) em `src/aresta_pipelines/`.
- **100% de cobertura comportamental** exigida em `pyproject.toml` (`--cov-fail-under=100`).
- **Proibição de mocks** (`unittest.mock`, `MagicMock`, `patch`, `monkeypatch`), utilizando bibliotecas de **Fakes determinísticos** (`src/aresta_pipelines/fakes/`) também testadas em `*_fake_test.py`.
- **Auditoria estrutural automatizada** em `configuracao_test.py` (espelhamento 1:1, ausência de mocks e ausência de imports de `fakes/` no código de produção).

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
  - `fakes/`: servidor HTTP/Range determinístico e cliente BigQuery fake usados apenas em testes.
- `scripts/`:
  - `piloto_recorte_a.py`: teste-piloto de 1 dia em todas as fontes + validação DuckDB.
  - `validar_piloto.py`: audita os Parquets já gravados no piloto via DuckDB.
  - `baixar_recorte_a.py`: download completo retomável do Recorte A.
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
