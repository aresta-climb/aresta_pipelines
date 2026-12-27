# Princípios de Engenharia Aresta (`aresta_pipelines`)

Para garantir que o nosso código, seja ele escrito por humanos ou por agentes autônomos de IA, se mantenha coeso, testável, sustentável, determinístico e simples, adotamos dez princípios basilares e inegociáveis (alinhados aos do `aresta_db` e demais repositórios do ecossistema Aresta Climb).

Estes princípios devem guiar toda e qualquer nova implementação, revisão ou refatoração neste repositório.

## I. Tudo em Português
Todo o repositório deve **OBRIGATORIAMENTE** ser em português brasileiro. Isso inclui, mas não se limita a: documentação, especificações, comentários de código, docstrings, mensagens de erro, nomes de módulos, classes, funções, métodos e variáveis.
*Exceções:* Nomes de bibliotecas de terceiros, APIs externas, nomes nativos de variáveis/modelos meteorológicos de provedores externos (`ecmwf_ifs`, `temperature_2m`, etc.) e termos técnicos consolidados do ecossistema.

## II. Modularidade e Desacoplamento (Library-First)
Toda funcionalidade DEVE começar e ser estruturada como uma biblioteca ou módulo independente em `src/aresta_pipelines/`.
- As bibliotecas devem ser autossuficientes, testáveis de forma isolada e claramente documentadas.
- Evite criar arquivos ou pacotes que sirvam apenas para fins puramente organizacionais; cada módulo separado deve ter um propósito funcional claro e uma interface pública coesa.
- Separe claramente coleta/ingestão, indexação de grades, auditoria de integridade e análise estatística — nunca misture lógica de domínio em scripts monolíticos.

## III. Testes Orientados a Comportamento e Espelhamento 1:1
Os testes devem validar **o que** o código faz (comportamento), e nunca **como** ele foi implementado internamente.
- **Espelhamento 1:1 Obrigatório**: QUALQUER arquivo `.py` de produção em `src/aresta_pipelines/` (exceto `__init__.py` puramente declarativos sem lógica) DEVE possuir um arquivo `_test.py` correspondente no **mesmo diretório**. Se decidimos separar código em um arquivo próprio, ele possui por definição uma interface pública que deve ser testada.
- **Um Teste por Comportamento (Behavior-Driven Testing)**: Cada função de teste deve verificar um único comportamento ou regra de negócio observável através da API pública do módulo (seguindo a estrutura *Dado/Quando/Então* ou *Preparar/Agir/Verificar*).
- **Proibição de Change-Detector Tests**: É estritamente proibido escrever testes acoplados à implementação interna (inspecionar atributos privados, verificar a sequência de chamadas de métodos auxiliares internos ou replicar a lógica de produção dentro do asserto). Uma refatoração interna que preserve o contrato público nunca deve quebrar os testes.

## IV. 100% de Cobertura Comportamental e TDD (Red-Green-Refactor)
O Desenvolvimento Orientado a Testes (Test-Driven Development) e a cobertura integral são **obrigatórios** e inegociáveis.
- **Ciclo Red-Green-Refactor**: Os testes DEVEM ser escritos e vistos falhar (*Red*) antes do início de qualquer implementação de código de produção (*Green*), seguidos de refatoração (*Refactor*).
- **100% de Unit Test Coverage via Comportamento**: Qualquer alteração submetida deve manter **100% de cobertura de testes** (`pytest --cov=aresta_pipelines --cov-fail-under=100`) atingida exclusivamente exercitando comportamentos reais pela interface pública.
- **Resolução de Cobertura pelo Design**: Se uma linha ou ramificação (`if/else`, `try/except`) não puder ser alcançada por um teste de comportamento público, **o defeito está no código de produção** (código morto, validação defensiva redundante ou acoplamento direto de I/O). A solução obrigatória é simplificar o código de produção ou remover a ramificação inalcançável — sendo proibido usar mocks internos ou chamar métodos privados para forçar cobertura artificial.

## V. Fidelidade de Produção, Anti-Mocking e Testes de Integração em Primeiro Lugar
A suíte de testes deve ser representativa do comportamento real dos pipelines em produção.
- **Testes de Integração e Fronteira em Primeiro Lugar**: Priorize testar os contratos reais (formatos binários `.om`, shards Zarr v3 + Blosc/Zstd, chunks PARDIG `zstd`, `2026.zip`, `indice.binarypb`, Parquet + DuckDB) em diretórios temporários reais (`tmp_path`).
- **Proibição de Mocks para Código Interno**: É proibido usar `unittest.mock`, `MagicMock`, `patch` ou `monkeypatch` para isolar classes, modelos, funções ou bibliotecas internas do próprio projeto. Use sempre implementações reais, sistema de arquivos temporário real (`tmp_path`) e DuckDB em memória real.
- **Bibliotecas `test-only` de Fakes Determinísticos**: Para fronteiras externas (HTTP S3/GCS/INMET/CEMADEN/Serving e BigQuery), devem ser utilizadas **bibliotecas `test-only` de Fakes determinísticos** (`*_fake.py`, incluindo micro-servidores HTTP locais em `127.0.0.1` servindo payloads binários reais e configuráveis para simular falhas determinísticas de rede/HTTP), evitando reimplementar stubs ad-hoc em cada arquivo de teste.
- **Fakes Também São Bibliotecas Testadas**: Toda biblioteca de Fake (`*_fake.py`) é uma biblioteca de primeira classe e DEVE obrigatoriamente possuir seu próprio arquivo de teste espelhado (`*_fake_test.py`) garantindo que o Fake cumpre fielmente o contrato real.
- **Isolamento Estrito de `*_fake.py` fora de Produção**: É proibido importar módulos `*_fake.py` em código de produção.

## VI. Simplicidade, Anti-Abstração e Documentação Contínua
O código DEVE ser simples, declarativo, bem documentado e fácil de compreender.
- Evite abstrações prematuras e códigos "espertos" (complexidade desnecessária). Siga a regra de ouro: *"Melhor um pouco de duplicação do que a abstração errada."*
- Pratique o DRY (Don't Repeat Yourself) de forma prudente: extraia apenas o que for óbvio e simples para reutilização clara.
- Mantenha docstrings explicando *o porquê* (intenção e invariantes) e atualize o `README.md` sempre que introduzir ou alterar módulos e fluxos.

## VII. Inegociabilidade Perante Código Legado (Regra do Escoteiro)
A existência de código ou testes legados que ainda não sigam integralmente estes padrões **NÃO é desculpa nem precedente** para violá-los.
- Agentes autônomos e desenvolvedores estão proibidos de imitar antipadrões presentes em arquivos vizinhos (como uso de `MagicMock`/`patch`, *change-detector tests* ou identificadores em inglês).
- Sempre que tocar em um arquivo ou módulo existente que viole este `AGENTS.md`, você DEVE refatorar o trecho e os testes afetados para que passem a seguir integralmente estes princípios.

## VIII. Fail-Fast e Proibição de Fallbacks Silenciosos
O código DEVE operar por padrão sob a filosofia **Fail-Fast** (falhar cedo, de forma ruidosa e explícita) e realizar **cortes limpos** ao evoluir schemas e coletores.
- **Proibição de Degradação Silenciosa e Engolimento de Erros**: É proibido usar blocos `try/except` genéricos que engulam exceções (`pass`, retorno silencioso de valores padrão mágicos) ou `except ImportError` para mascarar dependências ausentes. Se uma pré-condição, contrato ou invariante físico falhar, o sistema DEVE lançar exceção clara imediatamente.
- **Idempotência e Escrita Atômica**: Todo coletor ou transformador de dados DEVE gravar em arquivo temporário (`.tmp`) e mover atomicamente para o destino final, garantindo retomada segura após interrupções sem corromper partições Parquet.
- **Exceção Explícita (*Escape Hatch*)**: Degradações graciosas (como tolerar lacunas HTTP 404 legítimas em quadros ausentes do provedor) **SÓ** podem existir quando explicitamente documentadas no contrato da fonte e registradas nos metadados de auditoria (nunca silenciosamente convertidas em zero).

## IX. Proibição Absoluta de Dados Mockados em Produção e Privacidade Estrita
- **Zero Mock Data em Produção**: Nenhum valor meteorológico, métrica estatística, coordenada ou leitura observacional pode ser fabricado, inventado ou preenchido artificialmente em código de produção (`src/aresta_pipelines/`). Ausência de leitura deve permanecer `null` (nunca `0.0`).
- **Privacidade e Higiene de Repositório Público**: Este repositório é **público** sob licença `MPL-2.0`. É terminantemente proibido versionar a pasta `dados/`, arquivos `.parquet`, `.zip`, `.csv`, `.om`, credenciais GCP/Supabase ou quaisquer coordenadas/rótulos privados (`tipo = 'residencia_camera'`).
- **Proibição de Contornar CAPTCHAs**: Fontes protegidas por CAPTCHA (como o download histórico de CSVs no portal do CEMADEN) jamais devem ser automatizadas — o fluxo é estritamente manual para `dados/brutos/cemaden_manual/`.

## X. Fronteiras do Ecossistema, Licença MPL-2.0 e DCO
- **Papel de `aresta_pipelines`**: Repositório dedicado a pipelines locais/analíticos de ingestão histórica, armazenamento Parquet (`zstd`) e pesquisa/avaliação científica de modelos meteorológicos. Infraestrutura de produção (Edge Functions, Workers, migrations Supabase) permanece exclusivamente em `aresta_backend`, e contratos canônicos entre processos em `aresta_api`.
- **SPDX e DCO**: Todo arquivo de código-fonte deve conter cabeçalho SPDX `MPL-2.0` (`SPDX-FileCopyrightText` e `SPDX-License-Identifier: MPL-2.0`), e todos os commits devem ser assinados com DCO (`git commit -s`).

---
> **Nota para Agentes Autônomos**: Vocês estão estritamente obrigados a considerar este documento como diretriz de mais alta prioridade ao planejar arquitetura, sugerir refatorações ou implementar novas rotinas neste repositório.
