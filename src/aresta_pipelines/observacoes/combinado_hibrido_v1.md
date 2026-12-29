# Ficha Técnica — `combinado_hibrido_v1`

## Objetivo

Produzir a estimativa observacional pontual de máxima fidelidade para locais **sem pluviômetro instalado diretamente na parede** (em especial os **32 picos públicos de escalada**), refinando o fundo areal `combinado_areal_0p10_v1` com os resíduos locais de pluviômetros saudáveis vizinhos de `combinado_pontual_v1` sem jamais degradar estimativas em áreas isoladas.

## Fontes de Entrada

- `combinado_areal_0p10_v1` (estimativa areal `chuva_mm` e probabilidades `prob_chuva_{0p2,2,10}mm`).
- `combinado_pontual_v1` (pluviômetros limpos de `INMET` + `CEMADEN` dentro de um raio de até `30 km`).
- Cadastro público de picos (`dados/parquet/malha/pontos_recorte_a.parquet`).

## Regras de Limpeza e Método

1. Para cada instante `t`, calcula o resíduo local de cada pluviômetro vizinho limpo (`chuva_obs - chuva_areal`, e os resíduos binários equivalentes para os limiares `0,2`, `2,0` e `10,0 mm`).
2. Aplica **Residual Kriging / IDW exponencial** (`combinado_hibrido.py`) parametrizado pelo semivariograma empírico brasileiro: alcance exponencial `L = 5,5 km`, efeito pepita `53%` (teto máximo de correção `47%`, refletindo a micro-variabilidade natural sub-quilométrica de chuvas convectivas) e até `8` vizinhos mais próximos em `≤ 30 km`.
3. Acima de `~10 km`, o peso exponencial encolhe suavemente até `0,0`, convergindo de forma contínua para `combinado_areal_0p10_v1` puro.
4. Na avaliação sobre estações (`estacoes_leave_out_6h.parquet`), aplica estritamente ***leave-station-out*** (`excluir_propria_estacao = True`), nunca usando a própria estação alvo para estimar a si mesma.

## Métricas Validadas Out-of-Fold

- **Picos com pluviômetro limpo a `0–2 km` (`leave-station-out`):** reduz o MAE em **`-14,2%` (`6 h`)** e **`-17,1%` (`24 h`)**, elevando `r` de `0,902` para **`0,923`** e `CSI ≥ 2 mm` de `0,710` para **`0,753`**.
- **Ponderado nos 32 picos públicos (`6 h`):** reduz o MAE médio em **`-4,9%`** (`2,992 -> 2,845 mm`) e eleva `r` para **`0,9002`**, com **zero degradação** em picos isolados (`> 10 km`), ao contrário de modelos ML híbridos puros.

## Limitações Conhecidas

- Em pontos onde já existe um pluviômetro saudável diretamente no local, o valor medido em `combinado_pontual_v1` continua sendo a observação direta (o `combinado_hibrido_v1` destina-se a picos sem sensor na rocha e à avaliação *leave-station-out*).
- Os limiares `2,0 mm` (encharca) e `10,0 mm` (temporal) são cortes práticos iniciais para escalada e poderão ser calibrados por tipo de rocha (granito, arenito, calcário) em versões futuras.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
