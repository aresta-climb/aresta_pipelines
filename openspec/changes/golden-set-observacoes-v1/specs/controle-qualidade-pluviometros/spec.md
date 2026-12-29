# Spec Delta — Controle de Qualidade de Pluviômetros

## Purpose

Garante alinhamento temporal estrito em UTC e limpeza auditável das redes pluviométricas de solo (`INMET` e `CEMADEN`), produzindo `inmet_limpo_v1`, `cemaden_limpo_v1` e `combinado_pontual_v1` sem alterar os dados brutos originais.

## ADDED Requirements

### Requirement: Alinhamento temporal canônico em UTC
O sistema SHALL normalizar todos os timestamps observacionais estritamente em UTC (`AT TIME ZONE 'UTC'`) para a convenção canônica de início de janela `[t, t + Δt)`, convertendo fontes de fim de janela (`INMET`, `CEMADEN`, `INPE MERGE`) sem deslocamento de fuso local.

#### Scenario: Agregação horária do CEMADEN alinhada ao INMET
- **WHEN** leituras de 10 minutos do CEMADEN no intervalo `(14:00, 15:00]` UTC são agregadas para a hora canônica
- **THEN** elas SHALL ser somadas no mesmo bloco horário `[14:00, 15:00)` que a leitura `15:00` UTC do INMET e `hora_fim_utc = 15:00` UTC do INPE MERGE

#### Scenario: Independência do fuso local da máquina
- **WHEN** o pipeline executa em um host com fuso local diferente de UTC (como `America/Sao_Paulo`)
- **THEN** a data diária de todas as fontes observacionais SHALL ser derivada estritamente em UTC sem deslocamento de 24 horas

### Requirement: Filtragem física e de completude diária e subdiária
O sistema SHALL rejeitar leituras fisicamente impossíveis (`< 0 mm`, `> 50 mm/10 min` no CEMADEN, `> 120 mm/h` ou `> 300 mm/24 h`) e dias/blocos incompletos (`< 22 h` válidas no INMET, `< 20 h` distintas transmitindo no CEMADEN ou `< 5 h` válidas em blocos de `6 h`).

#### Scenario: Spike físico no CEMADEN
- **WHEN** uma estação CEMADEN registra leitura acima de `50 mm` em 10 minutos (ex.: `1.876,87 mm`)
- **THEN** o dia correspondente SHALL receber `qc_aprovado = false` e `qc_motivo = "extremo_fisico"` sem alterar o arquivo bruto original

#### Scenario: Estação offline não tratada como dia seco
- **WHEN** uma estação reporta menos de `20` horas distintas no dia (CEMADEN) ou menos de `22` horas válidas (INMET) com soma `0,0 mm`
- **THEN** o dia SHALL ser marcado como `qc_aprovado = false` e `qc_motivo = "completude_insuficiente"` em vez de ser aceito como dia seco

### Requirement: Regra simétrica em janela móvel de 31 dias contra consenso satelital independente
O sistema SHALL auditar cada dia completo de `INMET` e `CEMADEN` por meio de janela móvel centrada de `31` dias (`±15 d`) contra o consenso satelital independente `0,5 × PARDIG-NRT + 0,5 × NASA IMERG Late`, rejeitando submedição quando `S_sat >= 50 mm` e `S_est < 0,40 × S_sat` e rejeitando supermedição quando `S_est >= 50 mm` e `S_est > 2,50 × S_sat`.

#### Scenario: Detecção de báscula disparada em janela seca
- **WHEN** uma estação acumula `>= 50 mm` em 31 dias e supera `2,50 × S_sat` mesmo com `S_sat < 50 mm`
- **THEN** o dia SHALL ser marcado como `qc_aprovado = false` e `qc_motivo = "supermedicao_31d"`

#### Scenario: Preservação de chuva orográfica legítima em serra
- **WHEN** uma estação de montanha registra entre `0,40×` e `2,50×` do consenso satelital independente na janela de 31 dias
- **THEN** o dia SHALL ser mantido com `qc_aprovado = true`

### Requirement: Materialização auditável de inmet_limpo_v1, cemaden_limpo_v1 e combinado_pontual_v1
O sistema SHALL persistir os datasets limpos em Parquet (`zstd`) com escrita atômica contendo colunas explícitas de auditoria (`qc_aprovado`, `qc_motivo`, `razao_sat_31d`, `sat_31d_mm`, `est_31d_mm`, `origem_rede`), preservando os arquivos brutos inalterados.

#### Scenario: Geração de combinado_pontual_v1 a partir das duas redes limpas
- **WHEN** `inmet_limpo_v1` e `cemaden_limpo_v1` são consolidados em `combinado_pontual_v1`
- **THEN** cada registro SHALL preservar sua coluna `origem_rede` (`"inmet"` ou `"cemaden"`) e a coluna `qc_aprovado` permitindo filtrar `Tier A`, `Tier B` ou `Tier A + B` sem reprocessamento
