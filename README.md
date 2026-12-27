# Aresta Pipelines — Avaliação Histórica de Modelos Meteorológicos

Pipelines locais em Python para baixar, armazenar em **Parquet comprimido (`zstd`)** e avaliar a qualidade histórica dos modelos de previsão meteorológica relevantes para o **Aresta Climb** antes da evolução do pipeline de produção e da calibração dos pesos do consenso de chuva e secagem de rocha.

> **Privacidade e versionamento:** Toda a pasta `dados/` (Parquet, ZIPs, CSVs brutos, cadastros e relatórios locais) é ignorada no `.gitignore` e **nunca** é enviada ao GitHub. Registros privados do tipo `residencia_camera` jamais são consultados, logados ou versionados.

## Estrutura de Pastas

- `src/aresta_pipelines/`: bibliotecas modulares de ingestão, indexação de grades nativas, auditoria e análise.
  - `configuracao.py`: constantes do Recorte A (`2026-09-01` a `2026-12-27`), catálogo de modelos e variáveis.
  - `malha/`: montagem da malha espacial deduplicada (546 estações INMET + estações CEMADEN + 32 picos públicos) e mapeadores de grade nativa (WGS 84 regular, ECMWF O1280 Reduced Gaussian, DWD ICON icosaédrica).
  - `coletores/`: extratores idempotentes e retomáveis em Parquet (`zstd`):
    - `inmet.py` — histórico horário INMET 2026 (`2026.zip`)
    - `open_meteo_s3.py` — rodadas isoladas em `s3://openmeteo/data_run/` via `omfiles` HTTP Range
    - `weathernext3_gcs.py` — Google DeepMind WeatherNext 3 (`res_0p1`) via GCS Zarr v3 (`$0,00`)
    - `weathernext3_bq.py` — `dryRun` e consulta BigQuery de referência do WeatherNext 3
    - `pardig_nrt.py` — PARDIG-NRT (`0,10°`, 15 min, recorte Brasil inteiro)
    - `cemaden_csv.py` — ingestor dos CSVs baixados manualmente pelo portal CEMADEN (com CAPTCHA)
  - `auditoria/`: verificação de completude, integridade e cobertura por fonte/modelo.
  - `analise/`: (Fase 2, após montagem da base) métricas de detecção de chuva, secagem, latência e consenso.
- `scripts/`:
  - `piloto_recorte_a.py` — teste-piloto de 1 dia por fonte + `dryRun` BigQuery dos 4 meses.
  - `baixar_recorte_a.py` — download completo retomável do Recorte A.
- `dados/` (**local apenas — ignorado no Git**):
  - `brutos/inmet/` — `2026.zip` e CSVs originais
  - `brutos/cemaden_manual/` — CSVs baixados manualmente no portal do CEMADEN
  - `brutos/catalogos/` — `indice.binarypb` e cadastros locais (INMET, CEMADEN, picos)
  - `brutos/grades_estaticas/` — arquivos estáticos (`HSURF.om`, `coordinates.om`) do Open-Meteo
  - `parquet/malha/` — pontos do Recorte A e tabelas de mapeamento por grade
  - `parquet/observacoes/{inmet,cemaden,pardig_nrt}/` — observações particionadas (`zstd`)
  - `parquet/previsoes/{open_meteo,weathernext_3}/` — previsões particionadas por modelo/data (`zstd`)
  - `piloto/` — artefatos do teste-piloto de 1 dia
  - `estado/` — manifestos de progresso para retomada idempotente
  - `relatorios/` — gráficos PNG/HTML e tabelas geradas na fase de avaliação

## Como Executar

```powershell
uv sync
uv run python scripts/piloto_recorte_a.py
```

## Download Manual do CEMADEN (CAPTCHA)

Coloque os arquivos CSV baixados manualmente do portal oficial do CEMADEN (Mapa Interativo → Download de Dados Pluviométricos, UF × Mês/Ano em UTC) na pasta:

`dados/brutos/cemaden_manual/`

Os arquivos podem manter o nome original baixado pelo portal (ex.: `MG_2026_09.csv`, `SP_2026_12.csv` ou o padrão exportado pelo site) — o ingestor detecta automaticamente codificação, separador, UF e datas a partir do cabeçalho.
