# Ficha Técnica — `inmet_limpo_v1`

## Objetivo

Fornecer a série observacional pontual de referência **Tier A** (padrão meteorológico WMO) de precipitação horária/diária e das 8 variáveis de secagem da rocha das estações automáticas do INMET, livre de pluviômetros travados e sensores congelados, sem alterar os arquivos brutos originais.

## Fontes de Entrada

- **INMET 2026 (`dados/parquet/observacoes/inmet/`):** leituras horárias das estações automáticas oficiais (carimbo de fim de hora `(H-1, H]` UTC).
- **Consenso satelital independente de auditoria:** `0,5 × Google PARDIG-NRT + 0,5 × NASA GPM IMERG Late` (100% independente de pluviômetros de solo).
- **Cadastro de malha:** `dados/parquet/malha/pontos_recorte_a.parquet` (coordenadas e altitudes cadastradas).

## Regras de Limpeza e Método

1. **Alinhamento temporal estrito em UTC:** em `secagem_horario.parquet`, leituras instantâneas (`temp_c`, `ponto_orvalho_c`, `umidade_rel_pct`, `vento_vel_ms`, `vento_rajada_ms`, `vento_dir_graus`, `pressao_estacao_hpa`) preservam o instante exato `hora_utc = timestamp_utc`, enquanto variáveis acumuladas `(H, H+1]` (`chuva_mm` e `radiacao_global_wm2`) são alinhadas ao início canônico do intervalo `[H, H+1)` via `alinhamento_temporal.py`.
2. **Controle de qualidade de chuva (`qc_pluviometros.py`):**
   - Limites físicos: rejeita `< 0 mm`, `> 120 mm/h` ou `> 300 mm/24 h` (`extremo_fisico`).
   - Completude diária: exige `>= 22` horas válidas no dia UTC (`completude_insuficiente`).
   - Regra simétrica em janela móvel centrada de `31 dias (±15 d)`: quando `max(S_sat, S_est) >= 50 mm`, exige `0,40 × S_sat <= S_est <= 2,50 × S_sat`, rejeitando submedição (`submedicao_31d`) e supermedição (`supermedicao_31d`) e preservando chuva orográfica legítima em serras.
3. **Controle de qualidade independente por variável de secagem (`qc_secagem_inmet.py`):**
   - Máscara separada para `temp_c`, `ponto_orvalho_c`, `umidade_rel_pct`, `vento_vel_ms`, `vento_rajada_ms`, `vento_dir_graus`, `radiacao_global_wm2` e `pressao_estacao_hpa`.
   - Aplica limites físicos, consistência de Magnus (`|UR - UR_Magnus| <= 15 pp`), `Td <= T + 0,5 °C`, `rajada >= vento - 0,5 m/s`, bloqueio de radiação na madrugada (`03–07 UTC > 50 W/m²`), saltos horários abruptos, detecção de sensores travados (`flatline >= 24 h`, ou `48 h` para `UR == 100%`), imputação segura de radiação noturna (`0,0 W/m²` quando há `>= 4 h` diurnas `> 10 W/m²`) e alerta de cadastro barométrico (`> 30 hPa`).

## Métricas Validadas Out-of-Fold

- **Retenção de dias completos de chuva (set–nov/2026):** `97,41%` (`34.594` de `35.513` dias completos; `479` estações com dados limpos).
- **Concordância contra `cemaden_limpo_v1` (pares mais próximos, `24 h`):** `r = 0,960` a `≤ 1 km` (`MAE = 0,96 mm/d`), `r = 0,951` a `≤ 2 km` (`MAE = 1,12 mm/d`) e `r = 0,921` a `≤ 5 km` (`viés = 1,017×`), igualando o teto físico natural.
- **Cobertura de secagem limpa:** `449/543` (`82,7%`) estações com VPD limpo e `370/543` (`68,1%`) com pacote completo (`T + UR + Vento + Radiação`).

## Limitações Conhecidas

- O pacote histórico `2026.zip` é publicado mensalmente (~dia 4 do mês seguinte); dezembro/2026 entra automaticamente ao re-executar o pipeline com o ZIP fechado ou com token da API `apitempo.inmet.gov.br`.
- Densidade espacial reduzida perto dos 32 picos públicos (mediana `22,8 km`), motivo pelo qual é combinado ao `cemaden_limpo_v1` em `combinado_pontual_v1`.

## Comando de Reprodução

```bash
uv run python scripts/construir_golden_set_v1.py
```
