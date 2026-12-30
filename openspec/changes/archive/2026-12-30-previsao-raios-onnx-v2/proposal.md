# Proposta — Refresh Previsão de Raios 7d v2 (`MLP Wide & Deep Multi-Head ONNX`, Resiliência `NaN` e Invariantes Estruturais)

## Por quê (Evidência Científica)

A auditoria do modelo `previsao_raios_v1` (PR #21) após a correção `off-by-1` de `open_meteo` / `open_meteo_convectivo` (`PR #22`) e sob o protocolo unificado **5-Fold Espaço-Temporal Estrito (`±2 d` embargo, `N_oof = 1.010.100`)** revelou duas fragilidades críticas de produção agora resolvidas na `v2`:
1. **Colapso sob queda de `WeatherNext 3` (`WN3 = NaN`) na `v1`:** sem *Structured Model Dropout* e com consensos pré-calculados externamente, `v1` despencava para **`BSS = -0,66%`** (`-42,0%` nos `32` picos em `D0 06h`). A **`v2`** (`mlp_raios_multihead_7d_v2.onnx`, `403,2 KB`, `96` entradas brutas dos `12` pilares canônicos + `ifs025` CAPE, removendo `ARPEGE` e `CMA`) mantém **`BSS = +29,19%`** global (**`+29,85 pp`** vs `v1`) e **`+38,6%`** nos `32` picos em `D0 06h` (**`+80,6 pp`** vs `v1`), e ainda sobe no modo normal (`BSS +32,12% → +33,44%`, `ECE 0,0070 → 0,0025`, `D-7` nos `32` picos `+5,8 pp`).
2. **Eliminação de `1.561` violações físicas de inclusão de conjuntos (`p15 > p25` ou `p10 > p25`):** `v2` garante estruturalmente dentro do grafo ONNX `opset 17` (`Clip` + `Min`) **`0` violações físicas** em 100% do OOF e até sob **`100% NaN`**.

## O que muda (Corte Limpo conforme `AGENTS.md`)

### Dentro de escopo
- Evoluir `src/aresta_pipelines/raios/` em corte limpo para **`v2`** reutilizando `modelos_onnx/nucleo_mlp_onnx.py`:
  - `features_raios_7d.py`: contrato puro de **`96` entradas brutas (`COLUNAS_FEATURES_RAIOS_7D_V2`)** alinhado aos `12` pilares canônicos (+ `ifs025` CAPE, removendo `ARPEGE`, `CMA` e pré-agregações externas, zero `sin_doy/cos_doy`).
  - `modelo_mlp_onnx.py`: grafo `MLP Wide & Deep Residual Multi-Head ONNX` (`opset 17`) com âncoras dinâmicas (`log1p(CAPE)`, `log1p(prec)`), *Temperature Scaling* condicional a `IsNaN(wn3_chuva_sum)`, invariantes físicos estruturais `0 <= p_15_n2 <= p_25_n2 <= 1` e `0 <= p_25_n10 <= p_25_n2 <= 1` via `Min`, *Structured Model Dropout* e inferência operacional `prever_raios_operacional_onnx` com alerta Sentry sob `WN3 = NaN`.
  - `avaliacao_raios_5fold.py`: auditoria de invariantes `auditar_violacoes_inclusao_raios` e `exportar_pacote_modelo_raios_v2`.
- Substituir `mlp_raios_multihead_7d_v1.md` por `mlp_raios_multihead_7d_v2.md`, `scripts/treinar_previsao_raios_v1.py` por `scripts/treinar_previsao_raios_v2.py`, atualizar `tests/validador_fichas_tecnicas.py`, `arquitetura_mlp_multihead_onnx.md` e `README.md`, e publicar localmente o artefato GPU validado em `dados/modelos/previsao_raios_v2/`.

### Fora de escopo
- Contratos públicos `aresta_api`, backend de borda (`aresta_backend`) e UI no `aresta_app` (próxima etapa via `/explorar-pma`).
