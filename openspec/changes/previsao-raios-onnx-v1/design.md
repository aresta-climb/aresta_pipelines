# Design Técnico: Previsão Multi-Modelo de Raios até 7 Dias (`previsao-raios-onnx-v1`)

## Arquitetura Modular (`src/aresta_pipelines/raios/`)

```mermaid
flowchart TD
    A["11 Fontes Meteorológicas (6–168 h)<br/>WN3, AIFS ENS, IFS ENS, GEFS, IFS, ICON, GFS, ARPEGE, UKMO, CMA"] --> B["features_raios_7d.py<br/>106 features canônicas + NaN-safe + turnos BRT"]
    B --> C["modelo_mlp_onnx.py<br/>MLP Residual Multi-Head (212→128→128→3)<br/>+ Temperature Scaling + Exportador ONNX Opset 17"]
    C --> D["mlp_raios_multihead_7d_v1.onnx (~378 KB)<br/>Inferência CPU onnxruntime (mini-batch 512, ~61 MB RSS)"]
    D --> E["classificador_ux_raios.py<br/>4 Níveis UX + Tempestade Forte + Confiança D0–D7<br/>+ Combinação 06h–18h BRT e Alpine Start"]
    D --> F["avaliacao_raios_5fold.py<br/>CV Espacial 5-Fold 0,5° + Manifesto + Cópia Ficha Técnica"]
```

## Decisões de Engenharia

| Decisão | Escolha Adotada | Justificativa |
| :--- | :--- | :--- |
| **Motor de inferência** | `MLP Residual Multi-Head ONNX` (`onnxruntime` + `numpy`) | Vence `LightGBM`/`XGBoost` nos `32` picos em todos os `8` horizontes (`D0` `0,920` → `D-7` `0,847`), ocupa `378 KB` para 3 alvos juntos (`64×` menor que `LGB`), consome `61 MB` RSS (`3×` menos) e roda em `0,28 ms` sem `PyTorch` nem `scipy`. |
| **Exportação ONNX sem PyTorch** | Construção direta de grafo ONNX opset 17 via `onnx.helper` | Mantém CI e produção enxutos (zero `torch` `4,4 GB` nas dependências do repositório) e permite `100%` de cobertura em testes unitários rápidos. A CLI local `scripts/treinar_previsao_raios_v1.py` usa PyTorch CUDA quando disponível localmente para treinar nos `5,05M` de linhas em ~7 min e repassa as matrizes puras `PesosMlpRaiosMultiHead` para o mesmo exportador. |
| **Calibração (`ECE`)** | *Temperature Scaling* por cabeça (`logits / T_k`) embutido no grafo ONNX | Reduz `ECE` bruto de `~0,010` para `~0,002` sem alterar a ordenação (`AUC`) e adicionando apenas `12 bytes` ao artefato. |
| **Anti-vazamento** | `GroupKFold(5)` por blocos espaciais `0,5° × 0,5°` + *early stopping* interno espacial `10%` | Mede generalização real para picos/montanhas nunca vistos no treino e evita vazamento entre estações vizinhas. |
| **Isolamento de memória em lote** | Inferência `onnxruntime` em mini-lotes de `512` linhas | Mantém pico de RAM constante (`~62–65 MB`) tanto para `32` picos quanto para lotes históricos de milhões de linhas. |
| **Observabilidade e privacidade** | `executar_com_guarda_sentry` na CLI + filtro estrito `origem IN ('inmet', 'pico')` | Toda falha inesperada reporta ao Sentry `aresta_pipelines`; registros `residencia_camera` jamais entram na base ou artefatos. |

## Artefatos Gerados Localmente (`dados/modelos/previsao_raios_v1/`, gitignored)

- `mlp_raios_multihead_7d_v1.onnx`: modelo ONNX opset 17 calibrado (`~378 KB`, entrada `features [N, 106]`, saída `probs_3alvos [N, 3]`).
- `manifesto.json`: versão, lista ordenada das `106` features, temperaturas calibradas por cabeça, hash SHA-256 do `.onnx` e erro máximo de paridade NumPy vs ONNX.
- `metricas_5fold.json`: métricas OOF por horizonte (`D0` → `D-7`), `32` picos, dia inteiro `06h–18h BRT` e faixas empíricas de UX.
- `FICHA_TECNICA.md`: cópia automática de `src/aresta_pipelines/raios/mlp_raios_multihead_7d_v1.md`.
