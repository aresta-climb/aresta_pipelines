# Ficha Técnica — `combinado_hibrido_v2`

## Objetivo

Produzir a estimativa histórica pontual de chuva mais fiel disponível para os **`32` picos públicos de escalada** e para auditoria *leave-station-out* nas `4.583` estações limpas, combinando a base areal v2 (`combinado_areal_0p10_v2` em `MLP Residual Multi-Head ONNX`) com os resíduos observados nos pluviômetros saudáveis vizinhos (`combinado_pontual_v1`).

## Fontes de Entrada

- Base areal v2: `combinado_areal_0p10_v2` (`chuva_mm` e probabilidades calibradas `0,2 / 2 / 10 mm` geradas em `onnxruntime` CPU);
- Resíduos de solo limpos: `combinado_pontual_v1` (`4.583` estações públicas `INMET + CEMADEN` aprovadas pelo QC físico e de janela móvel `31 d`, zero registros privados `residencia_camera`).

## Regras de Limpeza e Método

1. **Residual Kriging / IDW Exponencial (`aresta_pipelines.observacoes.combinado_hibrido`):** para cada ponto alvo e bloco `6 h` UTC, busca até `8` pluviômetros limpos num raio de `30 km` via `cKDTree` geodésico 3D.
2. **Decaimento calibrado pelo semivariograma empírico:** `w_i = (1 - 0,53) × exp(-d_i / 5,5 km)`, com peso efetivo `α = min(0,47, 1 - ∏(1 - w_i))`. Acima de `~10 km`, o ajuste residual encolhe analiticamente a zero e converge suavemente para `combinado_areal_0p10_v2`.
3. **Avaliação sem vazamento (*leave-station-out*):** ao gerar `estacoes_leave_out_6h.parquet`, a própria estação alvo é estritamente excluída da lista de vizinhos. As probabilidades refinadas mantêm monotonicidade `0 <= p10 <= p2 <= p02 <= 1` e `chuva_mm >= 0`.

## Métricas Validadas Out-of-Fold

Avaliação estritamente *leave-station-out* sobre **`1.581.175` blocos `6 h`** (`381.149` dias `24 h`), vencendo o `combinado_hibrido_v1` em **todas as faixas de distância**:

| Faixa de Distância ao Vizinho (`6 h` / `24 h`) | `Híbrido v2` `r` | `Híbrido v1` `r` | `Híbrido v2` `MAE` | Redução de MAE vs v1 | `CSI ≥ 2 mm` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`≤ 2 km`** (`444.023` obs) | **`0,9239`** | `0,9209` | **`0,3678 mm`** | `-2,18%` | **`0,7405`** |
| **`2–5 km`** (`429.865` obs) | **`0,8924`** | `0,8892` | **`0,5366 mm`** | `-2,08%` | `0,7021` |
| **`5–10 km`** (`253.325` obs) | **`0,8920`** | `0,8872` | **`0,5197 mm`** | `-2,90%` | `0,7079` |
| **`> 10 km`** (`453.962` obs) | **`0,8782`** | `0,8715` | **`0,4408 mm`** | **`-4,32%`** | `0,7151` |
| **Total `6 h`** (`1.581.175` obs) | **`0,8964`** | `0,8920` | **`0,4590 mm`** | **`-2,88%`** | **`0,7161`** |
| **Total `24 h`** (`381.149` dias) | **`0,9222`** | `0,9185` | **`1,4794 mm`** | **`-2,98%`** | **`0,7977`** |

## Limitações Conhecidas

- Em picos remotos sem pluviômetros limpos a `< 10 km`, o valor coincide com `combinado_areal_0p10_v2` (peso residual médio de `0,2504` nos `32` picos públicos).
- Recomendado como camada de avaliação histórica nos picos e auditoria de chuva; para treino de modelos de previsão `7 d`, usar diretamente `combinado_pontual_v1` para evitar duplo alisamento de erros espaciais.

## Comando de Reprodução

```powershell
uv run --no-sync python -u scripts/construir_golden_set_v2.py
```
