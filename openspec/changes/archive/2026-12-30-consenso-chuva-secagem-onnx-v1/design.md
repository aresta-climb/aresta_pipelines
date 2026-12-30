# Design Técnico — Consenso Unificado de Chuva 7d e Secagem 7d (`MLP Wide & Deep Multi-Head ONNX v1`)

## 1. Arquitetura Modular (`src/aresta_pipelines/consenso/`)

O novo pacote `consenso/` reutiliza integralmente `aresta_pipelines.modelos_onnx.nucleo_mlp_onnx` (opset 17, `ConstrutorGrafoOnnx`, `adicionar_ancora_dinamica`, `inferir_sessao_onnx_cpu`, `auditar_artefato_onnx`) mantendo zero dependência de `PyTorch`, `XGBoost` ou `LightGBM` no runtime CPU:

```mermaid
flowchart TD
    N["modelos_onnx/nucleo_mlp_onnx.py"] --> S["consenso/consenso_secagem_onnx.py\n86 features -> [T, Td, W, Rad_3h] + UR/VPD\nInvariantes Td<=T, W>=0, 0<=Rad<=TOA"]
    N --> C["consenso/consenso_chuva_onnx.py\n6h (107) e 24h (86) -> [chuva, p02, p2, p10]\nTemp/Jensen condicional a IsNaN(WN3)"]
    P["consenso/pilares_canonicos.py\n12 pilares, contratos, Magnus UR/VPD, TOA 3h"] --> S
    P --> C
    S --> CLI1["scripts/treinar_consenso_secagem_v1.py"]
    C --> CLI2["scripts/treinar_consenso_chuva_v1.py"]
```

## 2. Contratos Exatos de Entrada/Saída (100% Compatíveis com os Artefatos GPU Validados)

| Artefato ONNX (`opset 17`) | Entrada (`float32`) | Saída (`float32`) | Coluna Sentinela `WN3 = NaN` |
| :--- | :---: | :---: | :---: |
| `consenso_secagem_v1_mlp_onnx.onnx` | `features [batch, 86]` | `secagem_t_td_w_rad [batch, 4]` | `wn3_t` (índice `0`) |
| `consenso_chuva_6h_v1_mlp_onnx.onnx` | `features [batch, 107]` | `previsoes_4cabecas [batch, 4]` | `wn3_imerg` (índice `0`) |
| `consenso_chuva_24h_v1_mlp_onnx.onnx` | `features [batch, 86]` | `previsoes_4cabecas [batch, 4]` | `wn3_imerg` (índice `0`) |

## 3. Garantias Físicas, Resiliência `NaN` e Observabilidade

- **Secagem (`consenso_secagem_onnx.py`):**
  - Pré-ajuste físico por célula nas âncoras dinâmicas (`T - 6,5 * dz_km` e `Td - 3,2 * dz_km`) re-normalizado sobre modelos vivos `~IsNaN` dentro do ONNX;
  - Ramo linear *Wide* sem clipping somado ao ramo residual *Deep* sobre a âncora física;
  - Saída garantida no grafo: `T = t_anc + δT`, `Td = Min(td_anc + δTd, T)`, `W = Clip(w_anc + δW, 0, inf)`, `Rad = Min(Clip(rad_anc + δRad, 0, inf), Clip(TOA, 0, inf))`.
- **Chuva `6 h` e `24 h` (`consenso_chuva_onnx.py`):**
  - Âncora dinâmica `log1p(prec)` ponderada por precisão sobre os `13` canais de precipitação dos `12` pilares vivos;
  - Ramo *Wide* + backbone residual *Deep*;
  - *Temperature Scaling* condicional (`temp_com_wn3` vs `temp_sem_wn3`) e fator de Jensen condicional (`fj_com_wn3` vs `fj_sem_wn3`) via `Where(IsNaN(wn3_imerg), ...)`, com monotonicidade `0 <= p10 <= p2 <= p02 <= 1` e `chuva_mm >= 0` no grafo.
- **Observabilidade Sentry:** ausência de `WeatherNext 3` em inferência operacional aciona alerta `warning` via `relatar_erro_sentry` sem interromper a previsão.
