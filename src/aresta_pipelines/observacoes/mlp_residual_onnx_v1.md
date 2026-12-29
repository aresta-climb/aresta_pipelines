# Ficha Técnica — `mlp_residual_onnx_v1`

## Objetivo

Fornecer uma alternativa **ultraleve e portável em formato padrão `ONNX` (opset 17)** para a fusão areal causal (`combinado_areal_0p10_v1`), capaz de rodar inferência multi-cabeça em CPU (`onnxruntime`) sem dependência de PyTorch ou XGBoost, com artefato compacto (`~321 KB` no modelo completo) e latência sub-milissegundo nos 32 picos.

## Fontes de Entrada

- As mesmas entradas causais `(t-1, t)` do perfil principal (`merge_mm`, `merge_lag1_mm`, `pardig_mm`, `pardig_lag1_mm`, `glm_flashes_25km`, `glm_lag1_25km`, `sin/cos hora UTC`, `latitude`, `longitude`, `macro_regiao`) mais a base residual `log1p(0,5 * (merge_mm + pardig_mm))`.

## Regras de Limpeza e Método

1. **Arquitetura Residual Multi-Cabeça (`fusao_areal_5fold.py`):** normaliza internamente as entradas no próprio grafo ONNX (`Sub`/`Div`), passa por duas camadas densas com ativação `ReLU`, soma a conexão residual direta à cabeça de intensidade (`log1p(chuva_mm)`) e produz em uma única passagem as 4 saídas `[log1p_chuva, logit_0p2mm, logit_2mm, logit_10mm]`.
2. **Exportação autossuficiente:** treinada em `NumPy` (otimizador Adam) e serializada diretamente via `onnx.helper` + validação obrigatória `onnx.checker.check_model` e checagem de paridade numérica contra `onnxruntime` (`erro_max_paridade < 1e-4`), sem exigir `PyTorch` no ambiente de CI ou produção.
3. Na inferência (`prever_mlp_onnx`), aplica `sigmoide` e restrição monotônica `p10 <= p2 <= p02`.

## Métricas Validadas Out-of-Fold

- **Benchmark 5-Fold espacial (GPU RTX 3070 → CPU ONNX, `6 h` / `24 h`):** `r = 0,882 / 0,902`, `CSI ≥ 2 mm (6 h) = 0,706`, `CSI ≥ 10 mm (24 h) = 0,719`, `MAE ≥ 1 mm = 3,07 / 4,54 mm`, `viés = 0,98×`.
- **Custo operacional em CPU (`onnxruntime`):** artefato **`~321 KB`** (ou `< 50 KB` no perfil compacto em NumPy), inferência em **`0,085 ms` nos 32 picos** (1 thread) e **`7,96 ms` em 10.000 linhas** (4 threads).

## Limitações Conhecidas

- Fica ligeiramente abaixo do `xgboost_hurdle_causal_v1` em correlação de extremos (`Δr ≈ -0,008` em `6 h`), sendo mantida como saída opcional para cenários de borda/CPU ultraleve.
- A versão leve em `NumPy` do pipeline CLI foi projetada para reprodutibilidade rápida sem GPU; para retreino de grande escala com `1,57M` de linhas em GPU, utiliza-se o pipeline acelerado na RTX 3070.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
