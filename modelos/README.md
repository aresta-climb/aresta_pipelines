# Suíte Versionada de Modelos ONNX (`MLP Multi-Head ONNX`) — Aresta Climb

Esta pasta versiona diretamente no Git os **`5` artefatos de produção ONNX (`opset 17`, `ir_version = 9`)** da suíte meteorológica unificada do **Aresta Climb** (`1,52 MB` no total), acompanhados de seus manifestos científicos, métricas *out-of-fold* (Validação Cruzada **5-Fold Espaço-Temporal Estrita `±2 dias`**), Fichas Técnicas humanas e do guia arquitetural [arquitetura_mlp_multihead_onnx.md](../src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md).

> **Segurança e Privacidade:** Todos os modelos foram treinados exclusivamente sobre estações públicas (`INMET`, `CEMADEN`) e os `32` picos públicos do catálogo Aresta Climb — **zero** coordenadas ou rótulos privados (`residencia_camera`), **zero** caminhos locais de máquina e **zero** dados brutos de `dados/`.

## Inventário dos Modelos Versionados

| Modelo ONNX (`opset 17`) | Pasta | Entrada → Saída | Tamanho | SHA-256 (prefixo) | Ficha Técnica |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`combinado_areal_v2_mlp_onnx.onnx`** | [`golden_set_v2/`](golden_set_v2/) | `features [B, 18]` → `previsoes_4cabecas [B, 4]` | `287,3 KB` | `ac312e61e6af` | [mlp_residual_onnx_v2.md](golden_set_v2/mlp_residual_onnx_v2.md) |
| **`consenso_secagem_v1_mlp_onnx.onnx`** | [`consenso_v1/`](consenso_v1/) | `features [B, 86]` → `secagem_t_td_w_rad [B, 4]` | `220,5 KB` | `ec03b4120640` | [consenso_secagem_v1_mlp_onnx.md](consenso_v1/consenso_secagem_v1_mlp_onnx.md) |
| **`consenso_chuva_6h_v1_mlp_onnx.onnx`** | [`consenso_v1/`](consenso_v1/) | `features [B, 107]` → `previsoes_4cabecas [B, 4]` | `313,2 KB` | `1daf72055454` | [consenso_chuva_6h_v1_mlp_onnx.md](consenso_v1/consenso_chuva_6h_v1_mlp_onnx.md) |
| **`consenso_chuva_24h_v1_mlp_onnx.onnx`** | [`consenso_v1/`](consenso_v1/) | `features [B, 86]` → `previsoes_4cabecas [B, 4]` | `295,3 KB` | `941ad4809687` | [consenso_chuva_24h_v1_mlp_onnx.md](consenso_v1/consenso_chuva_24h_v1_mlp_onnx.md) |
| **`mlp_raios_multihead_7d_v2.onnx`** | [`previsao_raios_v2/`](previsao_raios_v2/) | `features [B, 96]` → `probs_3alvos [B, 3]` | `403,2 KB` | `75b3b8306871` | [FICHA_TECNICA.md](previsao_raios_v2/FICHA_TECNICA.md) |

O registro programático completo (com hashes `SHA-256` integrais e contratos de entrada/saída) fica em [`catalogo_modelos.json`](catalogo_modelos.json).

## Garantias Auditadas Automaticamente no CI

Toda alteração no repositório executa `tests/validador_modelos_onnx_test.py` em CPU (`onnxruntime` + `numpy`, sem `PyTorch`/`XGBoost`/`LightGBM`), validando:
1. **Integridade criptográfica (`SHA-256`):** todo `.onnx` bate exatamente com [`catalogo_modelos.json`](catalogo_modelos.json);
2. **Contrato do grafo ONNX (`opset 17`):** `onnx.checker.check_model`, presença explícita do nó `IsNaN`, nomes/dimensões exatas dos tensores alinhados aos contratos Python em `src/aresta_pipelines/`;
3. **Inferência CPU real em 3 regimes (`normal`, queda da fonte líder `MERGE`/`WN3 = NaN` e `100% NaN`):** `0` saídas `NaN`/`Inf` e `0` violações físicas (`0 <= p10 <= p2 <= p02 <= 1`, `chuva >= 0`, `Td <= T`, `W >= 0`, `0 <= Rad <= TOA`, `0 <= p15 <= p25 <= 1`, `0 <= p10 <= p25 <= 1`);
4. **Sincronia documental (`zero drift`):** cópias de Fichas Técnicas e `arquitetura_mlp_multihead_onnx.md` dentro de `modelos/` são idênticas às fontes canônicas em `src/aresta_pipelines/`;
5. **Higiene de repositório público:** zero caminhos absolutos de máquina local ou registros privados em qualquer `.json`/`.md` sob `modelos/`.
