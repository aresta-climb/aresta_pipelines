# Tasks

## 1. Infraestrutura Analítica e Alinhamento Temporal UTC

- [ ] 1.1 Configurar dependências analíticas em `pyproject.toml` (`scikit-learn`, `xgboost` em grupo dedicado e `torch`/`onnxruntime` no extra opcional `[onnx]`), mantendo o `uv sync --frozen --no-dev` do CI de coleta 30 min leve e sem GPU obrigatória.
- [ ] 1.2 Implementar em TDD (`alinhamento_temporal_test.py` → `alinhamento_temporal.py`) a normalização canônica estrita em UTC (`AT TIME ZONE 'UTC'`) para início de janela `[t, t + Δt)` cobrindo `INMET`, `CEMADEN`, `INPE MERGE`, `PARDIG-NRT`, `NASA IMERG Late` e `GOES-19 GLM`, garantindo independência do fuso local da máquina e máscara explícita de lacunas HTTP 404 do PARDIG.

## 2. Fase A — Controle de Qualidade de Pluviômetros, Secagem INMET e Raios GLM

- [ ] 2.1 Implementar em TDD (`qc_pluviometros_test.py` → `qc_pluviometros.py`) os filtros físicos (`< 0 mm`, `> 50 mm/10 min`, `> 120 mm/h`, `> 300 mm/24 h`), completude diária/subdiária (`>= 22 h` INMET, `>= 20 h` CEMADEN, `>= 5/6 h` blocos 6 h) e a regra simétrica em janela móvel de `31 d (±15 d)` sobre o consenso `0,5 × PARDIG + 0,5 × IMERG` (`max(S_sat, S_est) >= 50 mm`, faixa `[0,40; 2,50]`), gerando `inmet_limpo_v1`, `cemaden_limpo_v1` e `combinado_pontual_v1` com colunas explícitas de auditoria (`qc_aprovado`, `qc_motivo`, `razao_sat_31d`, `sat_31d_mm`, `est_31d_mm`, `origem_rede`).
- [ ] 2.2 Implementar em TDD (`qc_secagem_inmet_test.py` → `qc_secagem_inmet.py`) a máscara independente por variável para as 8 grandezas não-pluviométricas do INMET (`temp_c`, `ponto_orvalho_c`, `umidade_rel_pct`, `vento_vel_ms`, `vento_rajada_ms`, `vento_dir_graus`, `radiacao_global_wm2`, `pressao_estacao_hpa`), incluindo limites físicos, consistência termodinâmica de Magnus, detecção de `flatline >= 24 h` (`48 h` para `UR == 100%`), imputação segura de radiação noturna (`23–08 UTC`) e flag de desvio barométrico de altitude (`> 30 hPa`).
- [ ] 2.3 Implementar em TDD (`golden_label_glm_test.py` → `golden_label_glm.py`) o agregador geodésico horário (`cKDTree` 3D) dos flashes brutos do `NOAA GOES-19 GLM` sem duplicatas na fronteira de meia-noite UTC, gerando `raios_glm_horario_v1` (`flashes_10/15/25/35/50km`, `energia_fj_15/25km`, `dist_min_km`) e os rótulos canônicos de `3 h` e `6 h` (`tempestade_25km_n2`, `tempestade_15km_n2`, `tempestade_forte_25km_n10`).

## 3. Fase B — Calibração Individual, Fusão Areal 5-Fold e Combinado Híbrido

- [ ] 3.1 Implementar em TDD (`calibracao_satelites_test.py` → `calibracao_satelites.py`) o `Quantile Mapping` regional preservador de zeros (`0 → 0`) em validação cruzada espacial 5-Fold (`0,5° × 0,5°`), gerando `inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1` e seus artefatos JSON determinísticos (`~44 KB`) enquanto preserva `google_pardig`, `nasa_imerg_late` e `inpe_merge` puros intactos.
- [ ] 3.2 Implementar em TDD (`fusao_areal_5fold_test.py` → `fusao_areal_5fold.py`) o motor `XGBoost Two-Stage Hurdle Causal (t-1, t)` em `GroupKFold(5)` espacial `0,5° × 0,5°` para `1 h`, `6 h` e `24 h` sobre `INPE MERGE + PARDIG-NRT + GOES-19 GLM`, gerando `combinado_areal_0p10_v1` estritamente out-of-fold com `chuva_mm`, `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm`.
- [ ] 3.3 Implementar no módulo `fusao_areal_5fold.py` (com testes comportamentais) o modo de contingência `Satélite Puro Causal (PARDIG + IMERG + GLM)` quando `INPE MERGE` estiver indisponível — registrando `modo_fusao` e reportando o acionamento ao Sentry — e o exportador opcional `MLP Residual ONNX` para inferência CPU ultraleve.
- [ ] 3.4 Implementar em TDD (`combinado_hibrido_test.py` → `combinado_hibrido.py`) a camada pontual separada `combinado_hibrido_v1` sobre `combinado_areal_0p10_v1` + `combinado_pontual_v1` via `Residual Kriging / IDW` exponencial (`L = 5,5 km`, efeito pepita `53%`), garantindo avaliação estritamente *leave-station-out* nas estações, projeção nos 32 picos públicos e saídas `chuva_mm`, `prob_chuva_0p2mm`, `prob_chuva_2mm` e `prob_chuva_10mm`.

## 4. Orquestração CLI, Observabilidade Sentry e Fichas Técnicas

- [ ] 4.1 Implementar em TDD (`construir_golden_set_v1_test.py` → `scripts/construir_golden_set_v1.py` ou delegação para função testada em `src/aresta_pipelines/observacoes/orquestrador.py`) a execução idempotente de ponta a ponta das Fases A e B protegida por `executar_com_guarda_sentry`, gravando os `8+2` datasets em `dados/parquet/observacoes_limpas/` e os artefatos de modelo em `dados/modelos/golden_set_v1/`.
- [ ] 4.2 Criar as Fichas Técnicas em Markdown legíveis por humanos (PT-BR, sem ASCII art) em `docs/fichas_tecnicas/` para cada dataset e modelo entregue (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`, `inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`, `combinado_areal_0p10_v1`, `combinado_hibrido_v1`, `raios_glm_horario_v1`, `xgboost_hurdle_causal_v1`, `mlp_residual_onnx_v1`) e atualizar o `README.md`.
- [ ] 4.3 Implementar teste automatizado de governança em `tests/` (`validador_fichas_tecnicas_test.py` + `validador_fichas_tecnicas.py`) verificando a presença de todas as Fichas Técnicas obrigatórias e suas seções mínimas (Objetivo, Fontes de Entrada, Regras de Limpeza/Método, Métricas Validadas Out-of-Fold, Limitações Conhecidas e Comando de Reprodução).

## 5. Validação Final e Execução no Recorte A

- [ ] 5.1 Executar a suíte completa de testes com `uv run pytest --cov=aresta_pipelines --cov=tests --cov-report=term-missing` (`100%` de cobertura, zero mocks, SPDX `MPL-2.0` verde) e `uv run ruff check src scripts tests` sem erros.
- [ ] 5.2 Rodar `construir_golden_set_v1.py` localmente sobre os 4 meses do Recorte A (`2026-09-01` a `2026-12-27`), registrar as métricas reais out-of-fold reproduzidas nas Fichas Técnicas de `docs/fichas_tecnicas/` e confirmar ausência de dados binários/privados no `git status`.
