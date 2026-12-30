# Proposal

## Why

Antes de comparar, ranquear e calibrar os mais de 20 modelos de previsão meteorológica do Recorte A (`2026-09-01` a `2026-12-27`), precisamos de uma régua observacional de altíssima qualidade, livre de pluviômetros entupidos/disparados, desvios regionais severos de satélite (`-15%` a `-43%` no `INPE MERGE`), desalinhamentos horários de 1 h e falsos positivos ópticos. Nossos experimentos empíricos comprovaram que, aplicando controle de qualidade simétrico em janela móvel de `31 d`, calibração regional por `Quantile Mapping`, fusão espaço-temporal causal em validação cruzada 5-Fold (`0,5° × 0,5°`) e refinamento residual Kriging/IDW, atingimos o teto físico natural em solo (`r = 0,951` a `≤ 2 km`, `r = 0,921` a `≤ 5 km`, `viés = 1,003×`) e superamos todos os satélites isolados em todas as 5 regiões do Brasil.

## What Changes

- Introduzir camada canônica de alinhamento temporal estrito em UTC (`AT TIME ZONE 'UTC'`), unificando convenções de fim de janela (`INMET`, `CEMADEN`, `INPE MERGE`) e início de janela (`PARDIG-NRT`, `NASA IMERG Late`, `GOES-19 GLM`).
- Produzir os **8 datasets observacionais de chuva** (mantendo todas as fontes brutas 100% intocadas):
  1. `inmet_limpo_v1` (`Tier A` solo: chuva QC v1 + máscara independente por variável nas 8 grandezas de secagem do INMET);
  2. `cemaden_limpo_v1` (`Tier B` solo: chuva de alta densidade QC v1);
  3. `combinado_pontual_v1` (união `Tier A + B` com colunas de auditoria e origem);
  4. `google_pardig` (série pura + máscara explícita das 5 lacunas 404) e `pardig_nrt_calibrado_v1` (`Quantile Mapping` regional);
  5. `nasa_imerg_late` (série pura com `qualidade_imerg` preservada para QC independente e contingência Satélite Puro);
  6. `inpe_merge` (série pura) e `inpe_merge_calibrado_v1` (`Quantile Mapping` regional zero-preserving eliminando o viés de `-15%` a `-43%`);
  7. `combinado_areal_0p10_v1` (fusão 5-Fold espacial `0,5° × 0,5°` com **`XGBoost Two-Stage Hurdle Causal`** como motor principal — entradas `MERGE + PARDIG + GLM`, fallback `PARDIG + IMERG + GLM` — e exportador opcional **`MLP Residual ONNX`**, entregando lâmina esperada e probabilidades calibradas `P(≥ 0,2 mm)`, `P(≥ 2,0 mm)` e `P(≥ 10,0 mm)`);
  8. `combinado_hibrido_v1` (camada pontual unindo `combinado_areal_0p10_v1` + `Residual Kriging/IDW` com alcance `L = 5,5 km` e efeito pepita `53%` sobre vizinhos limpos de `combinado_pontual_v1`, estritamente *leave-station-out* nas estações e aplicado aos 32 picos públicos, incluindo `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm`).
- Produzir `raios_glm_horario_v1`: agregação horária geodésica exata (`cKDTree` 3D) dos `103,1M` flashes do `GOES-19 GLM` em raios de `10`, `15`, `25`, `35` e `50 km`, energia total e distância do raio mais próximo (`dist_min_km` até `50 km`), definindo o Golden Label canônico NWP (`25 km | 3 h e 6 h | N ≥ 2`) e o secundário de paredão (`15 km | 3 h | N ≥ 2`).
- Exigir e entregar **Ficha Técnica em Markdown legível por humanos** co-locada junto ao código em `src/aresta_pipelines/observacoes/<identificador>.md` (e copiada automaticamente junto aos artefatos de saída em `dados/`) para cada um dos datasets e modelos produzidos, em aderência integral ao `AGENTS.md` (100% PT-BR, TDD, 100% cobertura, zero mocks, SPDX MPL-2.0 e observabilidade Sentry).

**Fora de escopo desta change:** avaliação/benchmark dos modelos de previsão da Fase C (`WeatherNext 3`, `Open-Meteo`, `Dynamical.org`), alertas push ao vivo em produção (`aresta_backend`/`aresta_app`) e ingestão via token da API do INMET (o pipeline será 100% idempotente para reprocessar dezembro/2026 assim que o token ou o `2026.zip` completo chegar).

## Capabilities

### New Capabilities

- `controle-qualidade-pluviometros`: Limpeza simétrica em janela móvel de 31 dias (`max(S_sat, S_est) >= 50 mm`, faixa `[0,40; 2,50]`) e alinhamento temporal UTC estrito gerando `inmet_limpo_v1`, `cemaden_limpo_v1` e `combinado_pontual_v1` com colunas de auditoria.
- `controle-qualidade-secagem-inmet`: Máscara independente por variável nas 8 grandezas não-pluviométricas do INMET (temperatura, orvalho, UR, vento, rajada, direção, radiação solar e pressão) em `inmet_limpo_v1`.
- `calibracao-e-fusao-areal`: Calibração individual por `Quantile Mapping` regional (`inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`), fusão 5-Fold espacial `0,5°` em `combinado_areal_0p10_v1` (`XGBoost Hurdle Causal` + exportador opcional `MLP ONNX` + fallback Satélite Puro) e refinamento pontual `combinado_hibrido_v1` (`Residual Kriging/IDW` com probabilidades `0,2 / 2 / 10 mm`).
- `golden-label-raios-glm`: Agregação horária geodésica dos flashes brutos do `NOAA GOES-19 GLM` em `raios_glm_horario_v1` (`10/15/25/35/50 km`, energia e distância mínima) e derivação dos rótulos canônicos de trovoada.
- `fichas-tecnicas-datasets`: Documentação padronizada em Markdown legível por humanos co-locada em `src/aresta_pipelines/observacoes/` (e espelhada na pasta de saída de cada dataset/modelo em `dados/`) cobrindo cada dataset e modelo derivado, verificada por teste automatizado.

### Modified Capabilities

- *(Nenhuma capacidade existente modificada; esta é a primeira especificação formal OpenSpec do `aresta_pipelines`.)*

## Impact

- **Código novo (Python 3.13, `src/aresta_pipelines/observacoes/`):** módulos `alinhamento_temporal.py`, `qc_pluviometros.py`, `qc_secagem_inmet.py`, `calibracao_satelites.py`, `fusao_areal_5fold.py`, `combinado_hibrido.py`, `golden_label_glm.py` + respectivos `_test.py` (100% cobertura) e CLI orquestrador em `scripts/construir_golden_set_v1.py`.
- **Dependências (`pyproject.toml`):** adição de `scikit-learn` e `xgboost` nas dependências analíticas (e grupo opcional `[onnx]` / `[gpu]` para exportação `MLP ONNX` sem inflar o CI leve de coleta 30 min).
- **Documentação:** Fichas Técnicas co-locadas em `src/aresta_pipelines/observacoes/*.md` (1 ficha por dataset/modelo, copiadas também para `dados/parquet/observacoes_limpas/<dataset>/FICHA_TECNICA.md` e `dados/modelos/golden_set_v1/<modelo>.md` na execução) e atualização do `README.md`.
- **Armazenamento local (gitignored):** `dados/parquet/observacoes_limpas/` (os 8+2 datasets) e `dados/modelos/golden_set_v1/` (artefatos `.json`/`.ubj`/`.onnx`), preservando `dados/parquet/observacoes/` intacto e zero vazamento de dados privados.
