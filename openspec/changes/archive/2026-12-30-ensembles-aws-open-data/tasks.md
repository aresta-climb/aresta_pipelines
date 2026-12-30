# Tarefas: Migração de Ensembles para Buckets Públicos (Open Data)

## 1. Biblioteca Compartilhada de Resumo de Ensembles (TDD)
- [x] 1.1 Criar `src/aresta_pipelines/producao/resumo_ensemble_test.py` cobrindo quantis, spreads, probabilidades (`0,2/2/10 mm`, `CAPE 500/1000`), lista `chuva_membros_mm` arredondada em `0,1 mm`, matrizes com `NaN` e ausência opcional de variáveis (Red)
- [x] 1.2 Implementar `src/aresta_pipelines/producao/resumo_ensemble.py` e refatorar `coletor_ensemble_api.py` para reutilizá-lo mantendo 100% de cobertura (Green/Refactor)

## 2. Geradores Binários Reais no `ServidorHttpFake` (TDD)
- [x] 2.1 Adicionar `gerar_netcdf_mogreps_bytes` e suporte a `HEAD` real em `src/aresta_pipelines/fakes/servidor_http_fake.py`, com testes comportamentais em `src/aresta_pipelines/fakes/servidor_http_fake_test.py`

## 3. Coletor Direto de Ensembles Open Data (TDD)
- [x] 3.1 Criar `src/aresta_pipelines/producao/coletor_ensembles_open_data_test.py` com testes comportamentais reais via `ServidorHttpFake` cobrindo descoberta de rodada via `HEAD`, idempotência, `ncep_aigefs025` (GRIB2 `.idx` + Range + conversão K/m·s⁻¹), `ncep_gefs025_cape` (GRIB2 `.idx` + Range), `ecmwf_ifs025_ensemble_cape` (GRIB2 `.index` JSON-lines + `oper` + `enfo` + tolerância a `404` em ciclos curtos) e `ukmo_global_ensemble_20km` (NetCDF4 `h5py` `PT01H`/`PT03H` + conversão de unidades + cadência mista) (Red)
- [x] 3.2 Implementar `src/aresta_pipelines/producao/coletor_ensembles_open_data.py` atingindo 100% de cobertura comportamental (Green/Refactor)

## 4. Redução do `ensemble-api`, Integração no Orquestrador e Documentação
- [x] 4.1 Remover os 4 modelos migrados de `MODELOS_ENSEMBLE_API` em `src/aresta_pipelines/producao/coletor_ensemble_api.py` (mantendo apenas `dwd_icon_global_eps` e `cmc_gem_geps`) e atualizar `coletor_ensemble_api_test.py`
- [x] 4.2 Integrar `incluir_ensembles_open_data` e `ponteiros_ensembles_open_data` em `src/aresta_pipelines/producao/orquestrador_producao.py`, `scripts/coletar_datalake_producao.py` e `orquestrador_producao_test.py` (com isolamento de erro e Sentry)
- [x] 4.3 Criar Ficha Técnica `docs/fichas_tecnicas/ensembles_open_data_v1.md` e atualizar `README.md`
- [x] 4.4 Executar `uv run pytest --cov=aresta_pipelines --cov=tests --cov-report=term-missing`, `uv run ruff check src scripts tests` e `openspec validate ensembles-aws-open-data --strict` confirmando 100% de cobertura e zero violações
