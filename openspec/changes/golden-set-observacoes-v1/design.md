# Design — Golden Set de Observações (`Chuva`, `Secagem` e `Raios`)

## Context

Veja [proposal.md](proposal.md) para a motivação e escopo. O repositório `aresta_pipelines` possui `53,30 GiB` de dados brutos do Recorte A (`2026-09-01` a `2026-12-27`) em `dados/parquet/`, governança de 100% de cobertura comportamental via TDD sem mocks (`tests/governanca_testes_test.py`), validação SPDX `MPL-2.0` (`tests/validador_cabecalhos_spdx_test.py`) e reporte de erros ao Sentry (`aresta_pipelines` → `aresta-alertas-worker` → GitHub Issues).

## Goals / Non-Goals

**Goals:**
- Construir pipeline modular, idempotente e determinístico em `src/aresta_pipelines/observacoes/` gerando os **8 datasets de chuva** (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`, `google_pardig`, `nasa_imerg_late`, `inpe_merge` + `inpe_merge_calibrado_v1` + `pardig_nrt_calibrado_v1`, `combinado_areal_0p10_v1` e `combinado_hibrido_v1`), a camada de **secagem INMET** e **`raios_glm_horario_v1`**.
- Garantir **zero vazamento espacial** usando `GroupKFold(5)` por blocos de `0,5° × 0,5°` (~55 km) em todas as calibrações e fusões ML, e *leave-station-out* estrito no `combinado_hibrido_v1`.
- Viabilizar execução rápida em **CPU** (tanto em lote quanto nos 32 picos) via **`XGBoost Two-Stage Hurdle Causal`** (`~4,4 MB`, `21 ms/10k`, `0,76 ms/32 picos`) e exportador opcional **`MLP Residual ONNX`** (`~321 KB`, `0,085 ms/32 picos`).
- Documentar cada dataset e modelo com uma **Ficha Técnica em Markdown** legível por humanos co-locada em `src/aresta_pipelines/observacoes/<identificador>.md` e copiada automaticamente junto aos arquivos de saída em `dados/`.

**Non-Goals:**
- Comparar ou tunar os modelos de previsão da Fase C (próxima change OpenSpec após fechar o Golden Set).
- Automatizar downloads protegidos por CAPTCHA ou coletar dados privados (`residencia_camera`).
- Exigir GPU/PyTorch para rodar testes no CI padrão (PyTorch/ONNX ficam em extra opcional `[onnx]`, testado com Fakes/fixture leve quando ausente ou em grupo dedicado).

## Arquitetura Modular e Fluxo de Dados

```mermaid
flowchart TD
    subgraph Entrada["Parquets Brutos Intocados (dados/parquet/observacoes/)"]
        B1["inmet, cemaden, pardig_nrt, nasa_imerg_late, inpe_merge, goes19_glm"]
    end

    subgraph Modulos["src/aresta_pipelines/observacoes/ (TDD 100%)"]
        M1["alinhamento_temporal.py\nConvencao UTC [t, t+dt)"]
        M2["qc_pluviometros.py\nRegra simetrica 31d [0,40; 2,50]"]
        M3["qc_secagem_inmet.py\nMascara por variavel (8 sensores)"]
        M4["calibracao_satelites.py\nQM Regional zero-preserving (44 KB JSON)"]
        M5["fusao_areal_5fold.py\nXGBoost Hurdle Causal + fallback + ONNX opcional"]
        M6["combinado_hibrido.py\nResidual Kriging/IDW (L=5,5 km, nugget=53%)"]
        M7["golden_label_glm.py\ncKDTree 3D geodésico 10/15/25/35/50 km"]
    end

    subgraph Saida["Saidas Locais (gitignored) + Docs Versionados"]
        S1["dados/parquet/observacoes_limpas/ (8+2 datasets zstd)"]
        S2["dados/modelos/golden_set_v1/ (.json, .ubj, .onnx)"]
        S3["src/aresta_pipelines/observacoes/*.md (fichas co-locadas no Git + copiadas para dados/)"]
    end

    B1 --> M1
    M1 --> M2
    M1 --> M3
    M1 --> M4
    M2 --> M4
    M2 --> M5
    M4 --> M5
    M7 --> M5
    M2 --> M6
    M5 --> M6
    B1 --> M7

    M2 --> S1
    M3 --> S1
    M4 --> S1
    M4 --> S2
    M5 --> S1
    M5 --> S2
    M6 --> S1
    M7 --> S1
    Modulos -. "gera/valida" .-> S3
```

## Decisions

| Decisão Técnica | Escolha Adotada | Alternativas Consideradas | Racional Empírico (Recorte A) |
| :--- | :--- | :--- | :--- |
| **Alinhamento temporal** | Canônico `[t, t + Δt)` em UTC estrito (`AT TIME ZONE 'UTC'`), deslocando `INMET`, `CEMADEN` e `INPE MERGE` em `-1 h` / `ceil`. | `floor` direto ou fuso local BRT. | Evitou bug de 24 h no CHIRPS e salto de `r = 0,44 → 0,79` na hora `1 h` do CEMADEN vs INMET. |
| **QC de pluviômetros** | Regra **simétrica** (`max(S_sat, S_est) >= 50 mm`), janela móvel `31 d (±15 d)`, consenso `0,5 PARDIG + 0,5 IMERG`, faixa `[0,40; 2,50]`. | Filtro estático `91 d`, `PARDIG`-only ou assimétrico `[0,40; 2,20]`. | Regra simétrica eliminou básculas disparadas em meses secos (`r: 0,890 → 0,921`); teto `2,50` protege serras reais (`A618` Teresópolis); `31 d` captura entupimentos parciais sem explodir falsos positivos de `15 d`. |
| **Calibração 1-fonte** | `Quantile Mapping Regional (QM)` zero-preserving (`~44 KB` JSON). | Regressão Isotônica ou fator multiplicativo fixo. | Isotônica atribui `E[Y|X=0] > 0,2 mm` e derruba `CSI ≥ 0,2`; `QM` preserva `0 → 0`, zera viés regional do MERGE (`-43% → -0,2%`) e sobe `CSI ≥ 0,2` em `+2,4 pp`. |
| **Motor de fusão `combinado_areal_0p10_v1`** | **`XGBoost Two-Stage Hurdle Causal (t-1, t)`** sobre `MERGE + PARDIG + GLM` + fallback `Satélite Puro (PARDIG + IMERG + GLM)` + exportador opcional `MLP Residual ONNX`. | `LightGBM` (`8,3 MB`, 7× mais lento em 10k), incluir `IMERG` com `MERGE` (`Δr = +0,0001`), ou usar `t+1` histórico (`Δr = +0,0003`). | Empata no topo de acurácia (`r = 0,890` `6 h` / `0,916` `24 h`, `ECE = 0,0018`), pesa metade do LightGBM (`4,4 MB`), roda em `21 ms/10k` e `0,76 ms/32 picos`, e `t-1, t` serve tanto histórico quanto produção. |
| **Camada `combinado_hibrido_v1`** | `Residual Kriging / IDW` exponencial (`L = 5,5 km`, `nugget = 53%`) sobre `combinado_areal_0p10_v1`, com `prob_chuva_{0p2,2,10}mm`. | `Híbrido ML` puro em todas as distâncias. | No mascaramento controlado, `Híbrido ML` degrada acima de `10 km`, enquanto `Residual Kriging/IDW` encolhe analiticamente para zero (zero degradação acima de `10 km`, `-14%` a `-17%` MAE em `0–2 km`). |
| **Observabilidade e Testes** | `executar_com_guarda_sentry` na CLI `construir_golden_set_v1.py`, Fakes determinísticos para testes e fixtures sintéticas reais em `tmp_path`. | Mocks (`unittest.mock`) ou engolir exceções. | Cumpre integralmente o `AGENTS.md` (100% cobertura comportamental, zero mocks, falha ruidosa no Sentry). |

## Risks / Trade-offs

- **[INMET dezembro/2026 ainda pendente no `2026.zip`]** → O pipeline é 100% idempotente e já opera com `INMET` (`set–nov`) + `CEMADEN` (`set–dez`); assim que o token da API do INMET ou o `2026.zip` fechado chegar, basta re-executar `construir_golden_set_v1.py` para atualizar todos os datasets.
- **[Dependências pesadas (`xgboost`, `torch`, `onnxruntime`) no CI de coleta 30 min]** → Separar `scikit-learn` + `xgboost` em grupo de dependências analíticas (`uv sync --extra ml` ou grupo dedicado) e `torch`/`onnxruntime` no extra opcional `[onnx]`, preservando o boot rápido do workflow `coletar-datalake-estendido.yml` (que usa `uv sync --frozen --no-dev`).
- **[Reprodutibilidade entre execuções 5-Fold]** → Fixar `seed` determinística, ordenação canônica de blocos `0,5° × 0,5°` e gravação dos metadados de versão/hashes em cada manifesto de saída.
