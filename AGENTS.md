# Princípios de Engenharia Aresta (`aresta_pipelines`)

Para garantir que o nosso código, seja ele escrito por humanos ou por agentes autônomos de IA (como Google Antigravity e OPSX), se mantenha coeso, testável, sustentável, determinístico e simples, adotamos onze princípios basilares e inegociáveis (alinhados aos de `aresta_backend`, `aresta_db` e demais repositórios do ecossistema Aresta Climb).

Estes princípios devem guiar toda e qualquer nova implementação, revisão ou refatoração neste repositório.

## I. Tudo em Português
Todo o repositório deve **OBRIGATORIAMENTE** ser em português brasileiro. Isso inclui, mas não se limita a: documentação, especificações (OpenSpec), fichas técnicas, comentários de código, docstrings, mensagens de erro, nomes de módulos, classes, funções, métodos e variáveis.
*Exceções:* Nomes de bibliotecas de terceiros, APIs externas, nomes nativos de variáveis/modelos meteorológicos de provedores externos (`ecmwf_ifs`, `temperature_2m`, etc.), termos técnicos consolidados do ecossistema e títulos de seção exigidos em inglês pelo schema do OpenSpec.

## II. Modularidade e Desacoplamento (Library-First)
Toda funcionalidade DEVE começar e ser estruturada como uma biblioteca ou módulo independente em `src/aresta_pipelines/`.
- As bibliotecas devem ser autossuficientes, testáveis de forma isolada e claramente documentadas.
- Evite criar arquivos ou pacotes que sirvam apenas para fins puramente organizacionais; cada módulo separado deve ter um propósito funcional claro e uma interface pública coesa.
- Separe claramente coleta/ingestão, indexação de grades, controle de qualidade, calibração/fusão, auditoria de integridade e análise estatística — nunca misture lógica de domínio em scripts CLI monolíticos (`scripts/`).

## III. Testes Orientados a Comportamento e Espelhamento 1:1
Os testes devem validar **o que** o código faz (comportamento), e nunca **como** ele foi implementado internamente.
- **Espelhamento 1:1 Obrigatório**: QUALQUER arquivo `.py` de produção em `src/aresta_pipelines/` (e módulos auxiliares em `tests/`, exceto `__init__.py` puramente declarativos) DEVE possuir um arquivo `_test.py` correspondente no **mesmo diretório** (validado em CI por `tests/governanca_testes_test.py`).
- **Um Teste por Comportamento (Behavior-Driven Testing)**: Cada função de teste deve verificar um único comportamento ou regra de negócio observável através da API pública do módulo (seguindo a estrutura *Dado/Quando/Então* ou *Preparar/Agir/Verificar*).
- **Proibição de Change-Detector Tests**: É estritamente proibido escrever testes acoplados à implementação interna (inspecionar atributos privados, chamar métodos privados `._*()` ou replicar a lógica de produção dentro do asserto). Uma refatoração interna que preserve o contrato público nunca deve quebrar os testes.

## IV. 100% de Cobertura Comportamental e TDD (Red-Green-Refactor)
O Desenvolvimento Orientado a Testes (Test-Driven Development) e a cobertura integral são **obrigatórios** e inegociáveis.
- **Ciclo Red-Green-Refactor**: Os testes DEVEM ser escritos e vistos falhar (*Red*) antes do início de qualquer implementação de código de produção (*Green*), seguidos de refatoração (*Refactor*).
- **100% de Unit Test Coverage via Comportamento**: Qualquer alteração submetida deve manter **100% de cobertura de testes** (`pytest --cov=aresta_pipelines --cov=tests --cov-fail-under=100`) atingida exclusivamente exercitando comportamentos reais pela interface pública.
- **Resolução de Cobertura pelo Design**: Se uma linha ou ramificação (`if/else`, `try/except`) não puder ser alcançada por um teste de comportamento público, **o defeito está no código de produção** (código morto, validação defensiva redundante ou acoplamento direto de I/O). A solução obrigatória é simplificar o código de produção ou remover a ramificação inalcançável — sendo proibido usar mocks internos ou `# pragma: no cover` abusivo para forçar cobertura artificial.

## V. Fidelidade de Produção, Anti-Mocking e Testes de Integração em Primeiro Lugar
A suíte de testes deve ser representativa do comportamento real dos pipelines em produção.
- **Testes de Integração e Fronteira em Primeiro Lugar**: Priorize testar os contratos reais (formatos binários `.om`, shards Zarr v3 + Blosc/Zstd, chunks PARDIG `zstd`, GRIB2, NetCDF4 GLM, `2026.zip`, `indice.binarypb`, TAR POSIX `ustar`, Parquet + DuckDB) em diretórios temporários reais (`tmp_path`).
- **Proibição de Mocks para Código Interno**: É proibido usar `unittest.mock`, `MagicMock`, `patch`, `mocker` ou `monkeypatch` mutável (`setattr`/`delattr`/`setitem`/`delitem`) para isolar classes, modelos, funções ou bibliotecas internas do próprio projeto (validado por AST em `tests/governanca_testes_test.py`). Use sempre implementações reais, sistema de arquivos temporário real (`tmp_path`) e DuckDB em memória real.
- **Bibliotecas `test-only` de Fakes Determinísticos**: Para fronteiras externas (HTTP S3/GCS/INMET/CEMADEN/Serving, R2, Google Drive, Sentry e BigQuery), devem ser utilizadas **bibliotecas `test-only` de Fakes determinísticos** (`*_fake.py`, incluindo micro-servidores HTTP locais em `127.0.0.1` servindo payloads binários reais e configuráveis para simular falhas determinísticas de rede/HTTP), evitando reimplementar stubs ad-hoc em cada arquivo de teste.
- **Fakes Também São Bibliotecas Testadas**: Toda biblioteca de Fake (`*_fake.py`) é uma biblioteca de primeira classe e DEVE obrigatoriamente possuir seu próprio arquivo de teste espelhado (`*_fake_test.py`) garantindo que o Fake cumpre fielmente o contrato real.
- **Isolamento Estrito de `*_fake.py` fora de Produção**: É proibido importar módulos `*_fake.py` em código de produção (validado por AST).

## VI. Simplicidade, Anti-Abstração e Documentação Contínua (Fichas Técnicas Humanas)
O código DEVE ser simples, declarativo, bem documentado e fácil de compreender.
- Evite abstrações prematuras e códigos "espertos" (complexidade desnecessária). Siga a regra de ouro: *"Melhor um pouco de duplicação do que a abstração errada."*
- Pratique o DRY (Don't Repeat Yourself) de forma prudente: extraia apenas o que for óbvio e simples para reutilização clara.
- Mantenha docstrings explicando *o porquê* (intenção e invariantes) e atualize o `README.md` sempre que introduzir ou alterar módulos e fluxos.
- **Ficha Técnica Obrigatória Co-locada por Dataset e Modelo**: Todo dataset derivado (`inmet_limpo_v1`, `cemaden_limpo_v1`, `combinado_pontual_v1`, `inpe_merge_calibrado_v1`, `pardig_nrt_calibrado_v1`, `combinado_areal_0p10_v2`, `combinado_hibrido_v2`, `raios_glm_horario_v1`, etc.) e todo modelo estatístico/ML DEVE possuir um arquivo Markdown de **Ficha Técnica** legível por humanos **co-locado** junto ao módulo Python responsável (ex.: `src/aresta_pipelines/observacoes/<identificador>.md`) e replicado junto aos artefatos versionados em `modelos/` (e datasets em `dados/`), explicando em linguagem clara: objetivo, fontes de entrada, regras de limpeza/alinhamento, método matemático/ML, métricas medidas out-of-fold, limitações conhecidas e como reproduzir.

## VII. Inegociabilidade Perante Código Legado (Regra do Escoteiro)
A existência de código ou testes legados no repositório que ainda não sigam integralmente estes padrões **NÃO é desculpa nem precedente** para violá-los.
- Agentes autônomos e desenvolvedores estão proibidos de imitar antipadrões presentes em arquivos vizinhos (como mocks ad-hoc, *change-detector tests* ou identificadores em inglês).
- Sempre que tocar em um arquivo ou módulo existente que viole este `AGENTS.md`, você DEVE refatorar o trecho e os testes afetados para que passem a seguir integralmente estes princípios.

## VIII. Fail-Fast, Proibição de Fallbacks Silenciosos e Observabilidade Obrigatória no Sentry
O código DEVE operar por padrão sob a filosofia **Fail-Fast** (falhar cedo, de forma ruidosa e explícita), realizar **cortes limpos** ao evoluir contratos e schemas e reportar anomalias ao **Sentry** (projeto `aresta_pipelines`, roteado automaticamente para GitHub Issues via `aresta-alertas-worker`).
- **Proibição de Degradação Silenciosa e Engolimento de Erros**: É proibido usar blocos `try/except` genéricos que engulam exceções (`pass`, retorno silencioso de valores padrão mágicos) ou `except ImportError` para mascarar dependências ausentes. Se uma pré-condição, contrato ou invariante físico falhar, o sistema DEVE lançar exceção clara imediatamente.
- **Observabilidade Obrigatória no Sentry**: Todo pipeline recorrente de produção (`src/aresta_pipelines/producao/` e `scripts/coletar_datalake_producao.py`), novo ou refatorado, DEVE obrigatoriamente integrar `relatar_erro_sentry` enviando `environment` (`producao` no GitHub Actions, `dev` local), `level` (`error`/`fatal`), `git_sha`, `stacktrace` real e tag `service = "aresta_pipelines"` para reportar imediatamente ao Sentry qualquer falha crítica, violação de contrato, erro HTTP definitivo ou exceção não tratada de encerramento. É proibido ocultar falhas operacionais apenas em `print`/logs locais.
- **Idempotência e Escrita Atômica**: Todo coletor ou transformador de dados DEVE gravar em arquivo temporário (`.tmp`) e mover atomicamente para o destino final, garantindo retomada segura após interrupções sem corromper partições Parquet.
- **Exceção Explícita (*Escape Hatch*)**: Contingências ou degradações graciosas (como tolerar lacunas HTTP 404 legítimas em quadros ausentes ou acionar fallback Satélite Puro quando o `INPE MERGE` estiver fora do ar) **SÓ** podem existir quando explicitamente especificadas no contrato da fonte, registradas nos metadados de auditoria e reportadas ao Sentry quando causadas por falha inesperada.
- **Honestidade de Relato (Fail-Fast na Comunicação)**: Seja estritamente honesto em respostas, descrições de PR, diagnósticos e revisões: destaque com proeminência qualquer falha conhecida, lacuna de teste, verificação não executada ou pendente, efeito colateral fora do escopo ou dado ausente/parcial — nunca os omita nem minimize para aparentar sucesso. Trate *"testes passaram"* como fato restrito ao que foi exercitado, jamais como prova absoluta de ausência de defeitos.

## IX. Proibição Absoluta de Dados Mockados em Produção e Privacidade Estrita
- **Zero Mock Data em Produção**: Nenhum valor meteorológico, métrica estatística, coordenada ou leitura observacional pode ser fabricado, inventado ou preenchido artificialmente em código de produção (`src/aresta_pipelines/`). Ausência de leitura deve permanecer `null` (nunca `0.0`).
- **Privacidade e Higiene de Repositório Público**: Este repositório é **público** sob licença `MPL-2.0`. É terminantemente proibido versionar a pasta `dados/`, arquivos `.parquet`, `.zip`, `.tar`, `.csv`, `.om`, credenciais GCP/Supabase/Drive, DSNs em texto claro, caminhos absolutos de máquina local ou quaisquer coordenadas/rótulos privados (`tipo = 'residencia_camera'`). Os modelos compactos de inferência `.onnx` treinados exclusivamente em pontos públicos são versionados em `modelos/` com auditoria automática de integridade, invariantes físicos e higiene em CI (`tests/validador_modelos_onnx_test.py`).
- **Proibição de Contornar CAPTCHAs**: Fontes protegidas por CAPTCHA (como o download histórico de CSVs no portal do CEMADEN) jamais devem ser automatizadas — o fluxo é estritamente manual para `dados/brutos/cemaden_manual/`.
- **Relato Científico Sem Cherry-Picking**: Resultados nulos, degradações em subconjuntos *held-out* e limitações metodológicas (como desbalanceamento de baselines, vazamento de split ou lacunas de cobertura) devem receber igual destaque às métricas positivas nas Fichas Técnicas e relatórios de avaliação, restringindo a conclusão principal sempre que a evidência a enfraquecer.

## X. Governança OpenSpec, Pull Requests e DCO
- **OpenSpec antes de Funcionalidades Novas**: Toda nova camada de pipeline, dataset canônico ou modelo de calibração/fusão DEVE ser especificada previamente em `openspec/changes/<nome>/` (`proposal.md`, `specs/`, `design.md`, `tasks.md`) em português brasileiro antes da implementação em código de produção.
- **Pull Requests e DCO**: Evite `git push` direto na `main` em alterações de código; envie via branch e Pull Request com CI verde (100% cobertura + Ruff + testes de arquitetura) e garanta assinatura DCO (`git commit -s`) em todos os commits, inclusive atualizações do submódulo `aresta_api` (sem *detached HEAD*).

## XI. Fronteiras do Ecossistema, Contratos em `aresta_api` e Conformidade SPDX (MPL-2.0)
- **Papel de `aresta_pipelines`**: Repositório dedicado a pipelines analíticos/históricos, construção do Golden Set observacional, avaliação científica de modelos meteorológicos e coleta estendida do Data Lake v2 (GitHub Actions → R2 / Drive). Infraestrutura serverless de borda (Supabase Edge Functions, Cloudflare Workers, migrations SQL) reside exclusivamente em `aresta_backend`, e contratos canônicos entre processos em `aresta_api` (importados diretamente dos bindings gerados em `aresta_api/openapi/generated/python/`).
- **Cabeçalhos SPDX Obrigatórios (`MPL-2.0`)**: Todo arquivo `.py`, `.yml`, `.yaml` e `.toml` versionado no repositório (incluindo workflows, testes, `openspec/config.yaml` e `.openspec.yaml`) DEVE conter cabeçalho SPDX `MPL-2.0` e Copyright válidos nas 5 primeiras linhas (validado automaticamente em CI por `tests/validador_cabecalhos_spdx_test.py`).

---
> **Nota para Agentes Autônomos**: Vocês estão estritamente obrigados a considerar este documento como diretriz de mais alta prioridade ao planejar arquitetura, criar especificações OpenSpec, sugerir refatorações ou implementar novas rotinas neste repositório. Seja rigorosamente honesto em todas as suas respostas e relatórios: jamais oculte ou suavize limitações, etapas incompletas, chamadas pendentes ou contraevidências para entregar uma narrativa de sucesso.
