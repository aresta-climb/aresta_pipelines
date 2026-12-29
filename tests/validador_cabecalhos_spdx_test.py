# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais e guardião de conformidade SPDX (`MPL-2.0`) do `aresta_pipelines`."""

from __future__ import annotations

from pathlib import Path

from tests.validador_cabecalhos_spdx import (
    deve_ignorar_caminho_spdx,
    possui_cabecalho_spdx_valido,
    validar_cabecalhos_spdx_repositorio,
)

RAIZ_REPOSITORIO = Path(__file__).resolve().parent.parent


def test_possui_cabecalho_spdx_valido_aceita_formatos_oficiais_e_rejeita_invalidos() -> None:
    assert possui_cabecalho_spdx_valido(
        "# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors\n"
        "# SPDX-License-Identifier: MPL-2.0\n"
        "x = 1\n"
    )
    assert possui_cabecalho_spdx_valido(
        "\ufeff#!/usr/bin/env python3\n"
        "# SPDX-License-Identifier: MPL-2.0\n"
        "# Copyright (C) 2026-2027 Aresta Contributors\n"
    )
    assert not possui_cabecalho_spdx_valido("# SPDX-License-Identifier: MPL-2.0\nx = 1\n")
    assert not possui_cabecalho_spdx_valido("# Copyright (C) 2026 Aresta Climb Contributors\n")
    assert not possui_cabecalho_spdx_valido(
        "# Copyright (C) 2025 Aresta Climb Contributors\n# SPDX-License-Identifier: MPL-2.0\n"
    )


def test_deve_ignorar_caminho_spdx_exclui_submodulos_dados_e_lock() -> None:
    assert deve_ignorar_caminho_spdx(Path("aresta_api/build.py"))
    assert deve_ignorar_caminho_spdx(Path("dados/brutos/x.yaml"))
    assert deve_ignorar_caminho_spdx(Path("uv.lock"))
    assert not deve_ignorar_caminho_spdx(Path("src/aresta_pipelines/configuracao.py"))
    assert not deve_ignorar_caminho_spdx(Path("openspec/config.yaml"))


def test_validar_cabecalhos_spdx_repositorio_detecta_ausentes_e_vazio(tmp_path: Path) -> None:
    assert validar_cabecalhos_spdx_repositorio(tmp_path) == [
        "Nenhum arquivo elegível encontrado para validação SPDX."
    ]
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "bom.py").write_text(
        "# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors\n"
        "# SPDX-License-Identifier: MPL-2.0\n"
        "x = 1\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "ruim.yaml").write_text("chave: valor\n", encoding="utf-8")
    (tmp_path / "src" / "ignorado.txt").write_text("texto livre\n", encoding="utf-8")
    (tmp_path / "dados").mkdir()
    (tmp_path / "dados" / "fora.py").write_text("x = 1\n", encoding="utf-8")

    assert validar_cabecalhos_spdx_repositorio(tmp_path) == ["src/ruim.yaml"]


def test_guardiao_todos_os_arquivos_do_repositorio_possuem_spdx_mpl2() -> None:
    """Garante cabeçalho SPDX MPL-2.0 em todos os `.py`, `.yml`, `.yaml` e `.toml` do repositório."""
    erros = validar_cabecalhos_spdx_repositorio(RAIZ_REPOSITORIO)
    assert erros == [], "Arquivos sem cabeçalho SPDX MPL-2.0:\n" + "\n".join(erros)
