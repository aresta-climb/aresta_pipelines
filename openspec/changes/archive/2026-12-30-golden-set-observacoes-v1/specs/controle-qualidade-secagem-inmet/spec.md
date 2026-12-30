# Spec Delta — Controle de Qualidade das Variáveis de Secagem INMET

## Purpose

Aplica controle de qualidade independente por variável sobre as oito grandezas não-pluviométricas horárias do `INMET` em `inmet_limpo_v1`, eliminando sensores travados e anomalias físicas sem descartar sensores saudáveis da mesma estação.

## ADDED Requirements

### Requirement: Máscara independente por variável em inmet_limpo_v1
O sistema SHALL aplicar flags e máscaras de validação separadamente para cada variável de secagem (`temp_c`, `ponto_orvalho_c`, `umidade_rel_pct`, `vento_vel_ms`, `vento_rajada_ms`, `vento_dir_graus`, `radiacao_global_wm2` e `pressao_estacao_hpa`), mantendo válidas as demais medições sadias da mesma hora.

#### Scenario: Anemômetro travado não invalida temperatura nem chuva
- **WHEN** uma estação INMET permanece com `vento_vel_ms == 0,0` por `24` horas consecutivas ou mais enquanto `temp_c` e `chuva_mm` estão normais
- **THEN** somente `vento_vel_ms` SHALL ser anulada com flag de motivo `"flatline_24h"`, preservando `temp_c` e `chuva_mm` aprovados

### Requirement: Regras físicas, termodinâmicas e de sensores travados
O sistema SHALL invalidar valores fora dos limites físicos (`temp_c ∉ [-15; 50]`, `ponto_orvalho_c ∉ [-35; 35]`, `ponto_orvalho_c > temp_c + 0,5`, `|UR - UR_Magnus(T, Td)| > 15 pp`, `vento_rajada_ms < vento_vel_ms - 0,5`, `radiacao_global_wm2 ∉ [0; 1400]`, radiação `> 50 W/m²` entre `03–07 UTC`, saltos horários `|ΔT|>15`, `|ΔTd|>15`, `|ΔUR|>60`, `|ΔP|>15`) e sequências constantes (`flatline >= 24 h`, ou `>= 48 h` para `UR == 100%`).

#### Scenario: Imputação segura de radiação noturna ausente
- **WHEN** `radiacao_global_wm2` é nulo durante o período noturno (`23–08 UTC`) em uma estação que registrou pelo menos `4` horas diurnas válidas (`> 10 W/m²`) naquele dia
- **THEN** a coluna derivada de secagem SHALL tratar a radiação noturna como `0,0 W/m²` sem mascarar sensores mortos o dia inteiro

#### Scenario: Sinalização de erro de cadastro de altitude via pressão
- **WHEN** uma estação apresenta `|pressao_estacao_hpa - P_padrao(altitude_m)| > 30 hPa` de forma persistente
- **THEN** o sistema SHALL registrar uma flag de alerta de altitude cadastral sem descartar as variáveis de chuva e secagem da estação
