# Ficha Técnica — `consenso_secagem_v1_mlp_onnx` (Consenso de Secagem 7d)

## Objetivo

Prever simultaneamente as grandezas físicas que determinam a velocidade de secagem da rocha nos próximos **7 dias (`D0 06h BRT` até `D-7`, grade `3 h`)** — **Temperatura 2 m (`T`)**, **Ponto de Orvalho 2 m (`Td`)**, **Vento 10 m (`W`)**, **Radiação Solar `3 h` (`Rad`)** e, derivadas exatamente via Magnus-Tetens, **Umidade Relativa (`UR`)** e **Déficit de Pressão de Vapor (`VPD`)** — em um único artefato ONNX compacto (`220,5 KB`, `opset 17`, zero `PyTorch`/`LightGBM`/`XGBoost` em produção).

## Fontes de Entrada

Tensor `features` `float32[batch, 86]` na ordem de `COLUNAS_SECAGEM_86` (`aresta_pipelines.consenso.pilares_canonicos`), preservando `NaN` nativo:
- **`71` colunas individuais dos `12` pilares canônicos** (`wn3`, `aifs025`, `aifs_ens`, `aicon`, `icon` coalescido, `ifs_ens`, `ifs`, `ukmo`, `hgefs`, `aigfs`, `gfs`, `gefs` — com `cmc_gem`, `jma`, `cma` e `arpege` descartados por ablação);
- **`15` colunas de contexto físico/temporal:** `alt_km`, desníveis de célula `dz_{ifs,icon,gfs,025,ukmo}_km`, radiação astronômica `rad_toa_3h`, harmônicos diurnos `sin/cos_h1`, `sin/cos_h2`, `sin/cos_doy` (reservados para `>= 12` meses), `hor_dias` e `lead_efetivo_h` (sem `latitude`/`longitude`);
- Alvo observacional: `inmet_limpo_v1/secagem_horario.parquet` (`1.045.992` linhas horárias em `lag = 0 h`, `525` estações públicas válidas, zero `residencia_camera`).

## Método

Detalhes arquiteturais em [arquitetura_mlp_multihead_onnx.md](../modelos_onnx/arquitetura_mlp_multihead_onnx.md):
1. **Âncoras Dinâmicas Ponderadas por Precisão no Grafo ONNX:** pré-ajusta `T` (`-6,5 °C/km`) e `Td` (`-3,2 °C/km`) por célula e pondera apenas os pilares vivos (`~IsNaN`) re-normalizando automaticamente sob queda de qualquer fonte.
2. **Arquitetura *Wide & Deep* Multi-Head:** o ramo linear **Wide (sem clipping)** extrapola fisicamente o lapse-rate em alta montanha (`|Δz| ≥ 400 m`), somado ao backbone residual **Deep** treinado com perda multi-tarefa acoplada a `VPD` diferenciável e ***Structured Model Dropout*** (`20%` queda `WN3`, `15%` queda aleatória `1–3` modelos, `7%` quedas correlacionadas de família).
3. **Invariantes físicos estruturais no grafo:** `Td <= T` (`Min`), `W >= 0` (`Clip/Relu`), `0 <= Rad <= TOA` (`Clip` + `Min`) e zero `NaN`/`Inf` em `100%` dos lotes (inclusive `100% NaN`).

## Métricas Validadas Out-of-Fold

Validação cruzada **5-Fold Espaço-Temporal Estrita (`±2 d` embargo, `216.905` observações inéditas em espaço e tempo)** — vence `LightGBM`, `XGBoost`, `Ridge` e `WeatherNext 3` em **6/6 métricas**:

| Cenário / Modelo | Temp. 2 m (°C) | Orvalho $T_d$ (°C) | UR (pp) | Vento 10 m (m/s) | Rad. 3 h (W/m²) | **VPD (kPa)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `WeatherNext 3` isolado (`-6,5 °C/km`) | `1,239` | `1,189` | `6,88` | `1,146` | `99,7` | `0,2852` |
| `LightGBM` (4 regressores, COM WN3) | `1,173` | `1,176` | `6,65` | `0,919` | `94,2` | `0,2719` |
| `LightGBM SEM WN3` *(dedicado)* | `1,229` | `1,212` | `6,87` | `0,928` | `97,6` | `0,2824` |
| **`MLP ONNX v1` — Normal (`12` pilares)** | **`1,135`** | **`1,135`** | **`6,39`** | **`0,912`** | **`93,9`** | **`0,2629`** |
| **`MLP ONNX v1` — `WN3 = NaN` (mesmo `.onnx`)** | **`1,189`** | **`1,175`** | **`6,61`** | **`0,919`** | **`97,7`** | **`0,2733`** |
| **`MLP ONNX v1` — Alta Montanha (`\|Δz\| ≥ 400 m`)** | **`1,296`** *(vs `1,721` LGB)* | **`0,970`** *(vs `1,323` LGB)* | — | — | — | **`-24,7%` erro térmico** |

Auditoria CPU (`onnxruntime` 1 thread): **`220,5 KB`**, **`0,120 ms`** (1 pico 24 h), **`5,185 ms`** (32 picos × 7 d em grade 3 h), `max |Δ| = 4,88 × 10⁻⁴`, **`0` violações físicas**.

## Limitações Conhecidas

- Treinado sobre `60` dias (`out–nov/2026`, janela com INMET disponível); precisa ser retreinado após `12` meses completos e com a inclusão da API oficial do INMET (dez/2026+) e radiação `GOES-19 ABI DSRF`.
- Não inclui microclima local de face sombreada/ensolarada ou seeping (infiltração em rocha porosa), modelados na camada de produto.

## Comando de Reprodução

```powershell
uv run --no-sync python -u scripts/treinar_consenso_secagem_v1.py
```
