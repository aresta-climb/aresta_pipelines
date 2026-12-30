# Arquitetura Unificada `MLP Multi-Head ONNX` do Aresta Climb

## Objetivo

Documentar em linguagem clara a arquitetura unificada de redes neurais tabulares rasas exportadas em **ONNX (`opset 17`, `ir_version = 9`)** adotada em toda a suíte meteorológica do **Aresta Climb** — fusão observacional de chuva (**Golden Set v2**), previsão de **Secagem 7d**, previsão de **Chuva 7d (`6 h` e `24 h`)** e previsão de **Raios 7d**.

Esta arquitetura nasceu de uma restrição real de produção meteorológica para escalada em rocha no Brasil: **fontes meteorológicas caem, atrasam ou terminam em horizontes diferentes o tempo todo** (`WeatherNext 3` pode atrasar ou falhar no BigQuery, `INPE MERGE` pode atrasar no CPTEC, `PARDIG-NRT` tem quadros HTTP `404` legítimos, `UKMO 10 km` encerra em `54 h`, `DWD AICON` nasceu em out/2026), e o app precisa rodar inferência determinística em **CPU barata** (`< 6 ms`, `~61 MB` de RAM, sem `PyTorch`, `XGBoost` ou `LightGBM`), com **zero violações físicas** e **alta precisão em montanhas**.

---

## Fontes de Entrada e Padrão de Contrato

Todos os modelos da família compartilham o mesmo contrato estrito de fronteira:

1. **Entradas brutas com `NaN` nativo (zero pré-agregação externa enviesada):** cada fonte meteorológica ou sensor entra em suas próprias colunas `float32`. Quando um sensor ou modelo falha, expira além do alcance (`lead > 54 h`) ou ainda não foi publicado (`created_at_utc > t_consulta`), o cliente envia **`NaN` literal** — nunca `0,0` nem média pré-calculada fora do grafo.
2. **Sem harmônicos anuais (`sin_doy`/`cos_doy`) em bases `< 12` meses:** auditoria controlada em validação espaço-temporal provou que `sin_doy`/`cos_doy` treinados em `3–4` meses causam extrapolação fora de distribuição (OOD) severa em meses inéditos (`viés` caindo para `0,46×`). Apenas ciclos completos repetidos diariamente (`sin_hora`/`cos_hora`) e geometria solar física (`rad_toa_3h`) entram enquanto o Data Lake v2 não completa um ciclo anual inteiro.
3. **Sem vazamento de metadados privados ou de rede:** nenhuma coordenada `residencia_camera` entra em treino ou avaliação, e colunas presentes em apenas uma rede (como `altitude_m` no Golden Set de chuva) não entram como atalho espúrio.

---

## Método: Anatomia da Família `MLP Multi-Head ONNX`

Todos os modelos seguem a mesma espinha dorsal em 5 estágios compilados dentro de um único arquivo `.onnx` (`220 KB` a `380 KB`):

```mermaid
flowchart TD
    IN["1. Entrada Bruta float32 [batch, D]\nColunas individuais por sensor/modelo (NaN nativo)\n+ contexto físico/diurno (zero pré-agregação externa)"] --> NAN["2. Máscara Explícita IsNaN no Grafo ONNX\nis_nan = IsNaN(x) | valid = ~IsNaN(x)"]
    NAN --> ANC["3. Âncoras Dinâmicas Ponderadas por Precisão\n(Secagem, Chuva 7d e Raios v2)\nRe-normaliza pesos aprendidos sobre fontes VIVAS\n+ fallback seguro se 100% das fontes caírem"]
    NAN --> PREP["3b. Pré-processamento Embutido no Grafo\nImputação mediana -> log1p seletivo -> z-score [-10, 10]\nConcatenação explícita [x_norm, is_nan_float]"]
    ANC --> WIDE["4a. Ramo Linear Wide (SEM clipping)\nExtrapolação física contínua (ex.: lapse-rate em |Δz| ≥ 400 m)"]
    PREP --> DEEP["4b. Backbone Residual Deep\nLinear -> LayerNorm -> SiLU -> 2 Blocos Residuais (H = 128)"]
    ANC --> DEEP
    WIDE --> HEAD["5. Cabeças Multi-Tarefa + Calibração + Invariantes Físicos\nTemperature Scaling condicional a IsNaN(fonte_critica)\nMonotonicidade probabilística e limites físicos via Clip/Min/Relu"]
    DEEP --> HEAD
```

### Por que cada peça foi escolhida

| Componente Arquitetural | Problema que Resolve | Evidência Empírica no Aresta Climb |
| :--- | :--- | :--- |
| **Máscara `IsNaN` explícita no grafo** | Impede confundir "fonte fora do ar" com "valor mediano" ou "`0,0 mm`". | A rede distingue ativamente `MERGE = NaN` ou `WN3 = NaN` sem código `if/else` externo. |
| **Âncoras Dinâmicas Ponderadas por Precisão** | Modelos tabulares perdem escala quando a fonte líder (`WeatherNext 3`) cai. A âncora soma apenas os modelos vivos re-normalizando `softmax(logits) * ~IsNaN` dentro do ONNX. | Sob **queda total do `WeatherNext 3` (`WN3 = NaN`)**, o **mesmo `.onnx`** vence o `LightGBM SEM WN3` dedicado em Secagem (`T: 1,189` vs `1,229 °C`) e vence o `XGBoost SEM WN3` dedicado em Chuva 6 h (`BSS2: 0,2333` vs `0,2304`). |
| ***Structured Sensor / Model Dropout* no treino** | Sem simular quedas no treino, a rede se acomoda no melhor modelo (`WN3` ou `INPE MERGE`) e colapsa quando ele falha em produção. | Em cada mini-batch na GPU, `20–22%` das amostras mascaram a fonte líder inteira (`WN3` ou `MERGE`) e `20–30%` mascaram combinações aleatórias ou famílias inteiras (`ECMWF`, `ICON`, `PARDIG`). |
| **Ramo Linear *Wide* sem clipping** | Árvores de decisão (`XGBoost`/`LightGBM`) saturam em degraus constantes fora da massa central de altitudes. | Em **alta montanha (`|Δz| ≥ 400 m`)**, o ramo *Wide* extrapola a lei física de lapse-rate e corta o erro térmico em **`-24,7%`** vs `LightGBM` (`1,296` vs `1,721 °C`) e **`-34,4%`** vs `XGBoost`. |
| **Cabeças Multi-Tarefa + Invariantes Físicos no Grafo** | Evita treinar `4` a `8` modelos separados que divergem entre si (`p10 > p2`, `Td > T`, `chuva < 0`, `Rad > TOA`). | **`0` violações físicas** garantidas estruturalmente via nós `Min`, `Clip` e `Relu` em `100%` dos lotes (inclusive `100% NaN`). |
| ***Temperature Scaling* e Jensen Condicionais ao `NaN`** | Quando a fonte principal cai, a incerteza real aumenta; usar uma única temperatura subcalibra ou supercalibra o regime degradado. | Nó `Where(IsNaN(fonte_principal), T_sem, T_com)` ajusta calibração ótima nos dois regimes dentro do mesmo `.onnx`. |

---

## Métricas Validadas Out-of-Fold

Todos os novos modelos são avaliados sob o protocolo oficial anti-vazamento **Validação Cruzada 5-Fold Espaço-Temporal Estrita** (`GroupKFold(5)` por blocos espaciais `0,5° × 0,5°` × `5` janelas temporais contíguas com **embargo de `±2 dias`** entre treino e validação):

| Modelo ONNX (`opset 17`) | Tamanho | Latência CPU (`32` picos) | Resiliência `NaN` Nativa (mesmo `.onnx`) | Referência de Desempenho OOF (ET `±2 d`) |
| :--- | :---: | :---: | :--- | :--- |
| **`combinado_areal_v2_mlp_onnx.onnx`** | `287,3 KB` | `0,092 ms` | `MERGE`, `PARDIG 404`, `IMERG`, `GLM` | `r = 0,8757` (`6 h`) / `0,9059` (`24 h`); vence `XGBoost v1` nas `5` macro-regiões (`10,8×` menor). |
| **`consenso_secagem_v1_mlp_onnx.onnx`** | `220,5 KB` | `5,185 ms` *(7d × 3h)* | `WN3`, `AICON`, `UKMO`, `WN3+IFS+GFS` | Vence `LightGBM`/`XGBoost` em `6/6` variáveis (`T = 1,135 °C`, `VPD = 0,2629 kPa`, `-24,7%` em `|Δz|≥400 m`). |
| **`consenso_chuva_6h_v1_mlp_onnx.onnx`** | `313,2 KB` | `0,260 ms` | `WN3`, `AIFS`, `IFS+ICON+GFS`, `WN3+IFS+ICON` | `BSS ≥ 2 mm = 0,2682` (`+10,1 pp` vs Atual); `WN3 = NaN` vence `XGBoost SEM WN3` (`0,2333` vs `0,2304`). |
| **`consenso_chuva_24h_v1_mlp_onnx.onnx`** | `295,3 KB` | `0,218 ms` | `WN3`, `AIFS`, `IFS+ICON+GFS`, `WN3+IFS+ICON` | `BSS ≥ 2 mm = 0,4108` (vence `XGBoost COM WN3` em `D0..D-4`, `+7,4 pp` vs Atual). |
| **`mlp_raios_multihead_7d_v2.onnx`** | `403,2 KB` | `0,317 ms` | `WN3`, `ECMWF`, `ICON`, `WN3+ICON+GFS` | `AUC 0,8913 / BSS +33,4% / ECE 0,0025`; sob `WN3=NaN`: `+29,2%` (`+29,9 pp` vs `v1`, **`0` violações** vs `1.561` na `v1`). |

### Por que a família `MLP Multi-Head ONNX` superou `XGBoost` e `LightGBM` neste domínio?

1. **Menor memorização sinótica sob CV Espaço-Temporal:** ao trocar CV Espacial puro por CV Espaço-Temporal `±2 d`, o `LightGBM` degradou quase o dobro da `MLP Wide & Deep` (`+0,071 °C` vs `+0,037 °C` em temperatura), pois árvores memorizam regimes sinóticos específicos dos dias de treino compartilhados entre estações vizinhas.
2. **Pegada operacional 10×–16× menor e zero dependências pesadas:** toda a suíte de `5` modelos cabe em **`~1,5 MB`**, roda em **`onnxruntime` CPU single-thread + `numpy`** (`~61 MB` de RAM total), sem `PyTorch`, `XGBoost`, `LightGBM` ou `scipy` em inferência, facilitando futura execução em containers enxutos, Cloudflare/GCP workers ou até no próprio dispositivo.
3. **Um único arquivo por tarefa (fim da explosão combinatória de modelos de contingência):** em vez de manter modelos separados `com_merge`/`satelite_puro` ou `com_wn3`/`sem_wn3`, um único `.onnx` adapta pesos e temperatura dinamicamente conforme os sinais vivos no instante da consulta.

---

## Limitações Conhecidas

- **Sazonalidade anual pendente de 12 meses:** os modelos v1/v2 foram calibrados na janela primavera/início de verão (`set–dez/2026`). Ao acumular `12` meses completos no Data Lake v2 (`aresta_pipelines`), todos os modelos devem ser retreinados reabilitando o ciclo anual e incorporando os modelos recém-adicionados à coleta contínua (`GOES-19 ABI`, `CPTEC WRF 7 km`, `CPTEC MONAN 10 km`, `ECMWF IFS-ENS 12Z`).
- **Mudança de assinatura de entrada exige incremento de versão:** adicionar ou reordenar colunas exige novo arquivo versionado (`_v2`, `_v3`) e atualização do manifesto e da Ficha Técnica co-locada; nunca sobrescrever silenciosamente um `.onnx` mudando a ordem das features.
- **Dependência de GPU apenas no treino em escala:** o runtime e os testes unitários rodam 100% em CPU (`NumPy` + `onnxruntime`), mas o retreinamento completo sobre milhões de linhas (`Recorte A` / Data Lake v2) é acelerado opcionalmente via `PyTorch` CUDA nos scripts em `scripts/`.

---

## Comando de Reprodução

A integridade do núcleo compartilhado `modelos_onnx` e a auditoria de todas as Fichas Técnicas co-locadas são validadas em CPU sem GPU pelo comando abaixo:

```powershell
uv run --no-sync pytest src/aresta_pipelines/modelos_onnx/nucleo_mlp_onnx_test.py tests/validador_fichas_tecnicas_test.py
```
