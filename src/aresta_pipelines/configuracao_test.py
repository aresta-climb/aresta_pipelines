# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais de `configuracao.py` e invariantes arquiteturais do `AGENTS.md`."""

from __future__ import annotations

import ast
from pathlib import Path

from aresta_pipelines.configuracao import (
    DIR_DADOS,
    DIR_MODELOS,
    FONTES_DYNAMICAL,
    MAPA_FONTES_DYNAMICAL,
    MAPA_MODELOS_OPEN_METEO,
    MAPA_MODELOS_OPEN_METEO_CONVECTIVO,
    MODELOS_OPEN_METEO,
    MODELOS_OPEN_METEO_CONVECTIVO,
    RAIZ_REPOSITORIO,
    garantir_diretorios_base,
)

RAIZ_SRC = Path(__file__).resolve().parent


def test_catalogo_modelos_open_meteo_cobre_todos_os_15_globais_unicos():
    ids = [m.modelo_id for m in MODELOS_OPEN_METEO]
    assert len(ids) == 15
    assert len(set(ids)) == 15
    assert set(MAPA_MODELOS_OPEN_METEO.keys()) == set(ids)
    assert {"ecmwf_ifs", "ncep_gfs013", "ncep_gfs025", "dwd_icon", "dwd_icon_global_native", "dwd_aicon_global_native"} <= set(ids)
    assert len(MODELOS_OPEN_METEO_CONVECTIVO) == 8
    assert set(MAPA_MODELOS_OPEN_METEO_CONVECTIVO.keys()) <= set(ids)
    assert len(FONTES_DYNAMICAL) == 7
    assert {"ecmwf_ifs_ens", "ecmwf_aifs_ens", "noaa_gefs", "nasa_imerg_late", "ucsb_chirps_prelim"} <= set(MAPA_FONTES_DYNAMICAL.keys())


def test_garantir_diretorios_base_cria_arvore_idempotente(tmp_path: Path):
    assert DIR_MODELOS == RAIZ_REPOSITORIO / "modelos"
    assert DIR_DADOS not in DIR_MODELOS.parents
    garantir_diretorios_base(tmp_path)
    garantir_diretorios_base(tmp_path)
    assert (tmp_path / "brutos" / "cemaden_manual").is_dir()
    assert (tmp_path / "parquet" / "previsoes" / "open_meteo").is_dir()
    assert (tmp_path / "parquet" / "previsoes" / "weathernext_3").is_dir()
    assert (tmp_path / "parquet" / "observacoes" / "pardig_nrt").is_dir()


def test_espelhamento_1_para_1_e_isolamento_de_fakes_e_proibicao_de_mocks():
    """Garante os Princípios III e V do AGENTS.md em todo `src/aresta_pipelines/`."""
    arquivos_py = sorted(RAIZ_SRC.rglob("*.py"))
    for arq in arquivos_py:
        if arq.name == "__init__.py":
            continue
        if arq.name.endswith("_test.py"):
            arvore = ast.parse(arq.read_text(encoding="utf-8"))
            for no in ast.walk(arvore):
                if isinstance(no, ast.Import):
                    for alias in no.names:
                        assert "unittest.mock" not in alias.name, f"Mock proibido em {arq}"
                elif isinstance(no, ast.ImportFrom) and no.module:
                    assert "unittest.mock" not in no.module, f"Mock proibido em {arq}"
            continue

        teste_espelhado = arq.with_name(f"{arq.stem}_test.py")
        assert teste_espelhado.exists(), f"Falta teste espelhado 1:1 para {arq}"

        if not arq.name.endswith("_fake.py"):
            conteudo = arq.read_text(encoding="utf-8")
            assert "aresta_pipelines.fakes" not in conteudo, f"Código de produção importou Fake: {arq}"
