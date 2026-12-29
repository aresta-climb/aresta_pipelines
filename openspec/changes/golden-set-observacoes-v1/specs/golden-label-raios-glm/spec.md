# Spec Delta — Golden Label de Raios (NOAA GOES-19 GLM)

## Purpose

Agrega os flashes brutos do `NOAA GOES-19 GLM` em contagens geodésicas horárias ao redor dos pontos públicos do ecossistema, gerando `raios_glm_horario_v1` e definindo os rótulos canônicos de tempestade elétrica para avaliação de modelos convectivos.

## ADDED Requirements

### Requirement: Agregação horária geodésica em raios_glm_horario_v1
O sistema SHALL processar os arquivos diários de flashes do `NOAA GOES-19 GLM` usando distância geodésica exata sobre a esfera terrestre para cada ponto público (`32` picos e estações limpas), gravando por hora UTC `flashes_10km`, `flashes_15km`, `flashes_25km`, `flashes_35km`, `flashes_50km`, `energia_fj_15km`, `energia_fj_25km` e `dist_min_km` (até `50 km`, ou `null` quando ausente).

#### Scenario: Flashes na fronteira de meia-noite UTC sem duplicatas
- **WHEN** um arquivo diário do GLM contém flashes nos segundos finais do dia UTC anterior (`23:59:59 UTC`)
- **THEN** o agregador SHALL atribuir cada flash à sua hora UTC exata sem duplicar contagens entre partições adjacentes

### Requirement: Derivação de rótulos canônicos de tempestade elétrica
O sistema SHALL derivar a partir de `raios_glm_horario_v1` os rótulos booleanos canônicos em blocos de `3 h` e `6 h` para o benchmark de previsões convectivas: alvo principal `25 km` com `>= 2` flashes, alvo secundário de impacto no paredão `15 km` com `>= 2` flashes e classe de tempestade forte `25 km` com `>= 10` flashes.

#### Scenario: Supressão de flash óptico isolado
- **WHEN** ocorre apenas `1` flash isolado em `25 km` durante uma janela de `3 h`
- **THEN** o rótulo principal `tempestade_25km_n2` SHALL permanecer `false` enquanto a contagem bruta `flashes_25km = 1` permanece preservada para análises de sensibilidade
