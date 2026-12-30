# Ficha Técnica — `consenso_chuva_24h_v1_mlp_onnx` (Consenso de Chuva 7d — Diário `24 h BRT`)

## Objetivo

Prever em um único artefato ONNX (`295,3 KB`, `opset 17`, zero `PyTorch`/`XGBoost`) o volume acumulado diário (`chuva_mm`) e as probabilidades calibradas de chuva útil para escalada (`>= 0,2 mm`, `>= 2 mm` e `>= 10 mm`) em **dias civis completos de `24 h` em horário de Brasília** de **`D0 06h` até `D-6 19h BRT`**, além de alimentar os acumulados de `24 h / 48 h / 72 h` para secagem da rocha.

## Fontes de Entrada

Tensor `features` `float32[batch, 86]` na ordem de `COLUNAS_CHUVA_24H_86` (`aresta_pipelines.consenso.pilares_canonicos`), preservando `NaN` nativo:
- **`75` colunas brutas dos `12` pilares canônicos** (`wn3`, `aifs_ens`, `aifs_single`, `hgefs`, `aigfs`, `aicon`, `ifs_ens`, `gefs`, `ifs`, `icon`, `gfs`, `ukmo`), incluindo uniões probabilísticas `24 h` (`p02/p2/p10_union`) dos ensembles;
- **`11` colunas de contexto:** `lead_consulta_h`, `horizonte_dias`, `n_blocos`, `alt_km`, one-hot das `5` macro-regiões (`N..S`), `latitude` e `longitude` (**zero `sin_doy/cos_doy`**);
- Alvo de treino: **`combinado_pontual_v1`** (`364.810` dias-estação completos em `4.130` estações limpas).

## Método

Detalhes arquiteturais em [arquitetura_mlp_multihead_onnx.md](../modelos_onnx/arquitetura_mlp_multihead_onnx.md):
1. **Âncora Dinâmica de Chuva e Máscara `IsNaN` no Grafo ONNX:** re-normalização automática sobre os pilares vivos, garantindo zero vazamento sob queda total de `WeatherNext 3`.
2. ***Wide & Deep* Residual + *Structured Model Dropout*:** otimizado na GPU para combinar calibração probabilística de 3 limiares com fidelidade de volume em dias chuvosos (`24 h / 48 h / 72 h`).
3. **Calibração e Invariantes Estruturais no Grafo:** *Temperature Scaling* e fator de Jensen condicionais a `IsNaN(wn3_imerg)`, `0 <= p10 <= p2 <= p02 <= 1` e `chuva_mm >= 0`.

## Métricas Validadas Out-of-Fold

Validação cruzada **5-Fold Espaço-Temporal Estrita (`±2 d` embargo, `364.810` dias inéditos)**:

| Métrica / Cenário (`24 h BRT`) | Consenso Atual (`6 NWPs`) | `XGBoost` (`COM` / `SEM`) | **`MLP ONNX v1` (Completo)** | **`MLP ONNX v1` (`WN3 = NaN`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`BSS ≥ 2 mm` (Global `D0..D-6`)** | `0,3368` | `0,4104` / `0,3855` | **`0,4108`** *(vence XGB COM!)* | **`0,3840`** (`+4,7 pp` vs Atual) |
| **`AUC ≥ 10 mm` / `Viés Global`** | `0,866` / `1,04×` | `0,8939` / `0,99×` | **`0,8942`** / **`0,9955×`** | `0,884` / `0,99×` |
| **`ECE ≥ 2 mm` (Calibração)** | `0,0239` | `0,0069` / `0,0054` | **`0,0064`** | **`0,0038`** *(melhor calib.!)* |
| **Volume Dias Chuvosos `24 h` (`r` / viés)** | `0,486` / `0,813×` | `0,521` / `0,822×` | **`0,550`** / **`0,865×`** | `0,523` / `0,841×` |
| **Volume Dias Chuvosos `48 h` (`r` / viés)** | `0,536` / `0,971×` | `0,579` / `0,897×` | **`0,603`** / **`0,945×`** | `0,584` / `0,945×` |
| **Volume Dias Chuvosos `72 h` (`r` / viés)** | `0,580` / `1,029×` | `0,613` / `0,930×` | **`0,627`** / **`0,969×`** | `0,617` / **`0,988×`** |

Venceu o `XGBoost COM WN3` em **`5` de `7` horizontes (`D0..D-4`)** e **liderou a correlação linear `r` de volume de secagem nas 3 janelas (`24 h / 48 h / 72 h`)**. Auditoria CPU: **`295,3 KB`** (`14,9×` menor), **`0,218 ms`** para `32` picos (`6,9×` mais rápido), `max |Δ| = 1,45 × 10⁻⁴`, **`0` violações físicas**.

## Limitações Conhecidas

- Treinado em `85` dias (`04/10–27/12/2026`); precisa de retreinamento com `12` meses completos no Data Lake v2.
- Em dias com chuva rápida localizada à tarde, a previsão `24 h` deve ser lida em conjunto com os turnos de `6 h BRT` (`consenso_chuva_6h_v1_mlp_onnx`) para decisões de *alpine start*.

## Comando de Reprodução

```powershell
uv run --no-sync python -u scripts/treinar_consenso_chuva_v1.py --escala 24h
```
