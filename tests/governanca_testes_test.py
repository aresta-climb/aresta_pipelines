# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais e guardião AST da governança da suíte de testes do `aresta_pipelines`."""

from __future__ import annotations

from pathlib import Path

from tests.governanca_testes import (
    MetricasArquivoGovernanca,
    analisar_arquivo_governanca,
    coletar_arquivos_sem_espelho_teste,
    coletar_imports_fake_em_producao,
    coletar_metricas_repositorio,
    coletar_testes_prefixo_legado,
    validar_governanca_zero,
)

RAIZ_REPOSITORIO = Path(__file__).resolve().parent.parent


def test_analisar_arquivo_detecta_unittest_mock_mocker_e_patch(tmp_path: Path) -> None:
    arq = tmp_path / "modulo_test.py"
    arq.write_text(
        "import unittest.mock\n"
        "from unittest.mock import MagicMock, patch\n"
        "def test_x(mocker):\n"
        "    m = MagicMock()\n"
        "    with patch('os.getcwd'):\n"
        "        mocker.patch('os.listdir')\n"
        "        unittest.mock.patch.object(m, 'a')\n"
        "        assert m is not None\n",
        encoding="utf-8",
    )
    metricas = analisar_arquivo_governanca(arq, eh_teste=True, raiz=tmp_path)
    assert metricas.unittest_mock == 7
    assert metricas.monkeypatch_mutacao == 0


def test_analisar_arquivo_distingue_monkeypatch_mutacao_de_setenv(tmp_path: Path) -> None:
    arq = tmp_path / "env_test.py"
    arq.write_text(
        "def test_env(monkeypatch):\n"
        "    monkeypatch.setenv('SENTRY_DSN', 'http://x@127.0.0.1/1')\n"
        "    monkeypatch.setattr('sys.platform', 'linux')\n"
        "    monkeypatch.delattr('sys', 'argv', raising=False)\n"
        "    monkeypatch.setitem({}, 'a', 1)\n"
        "    monkeypatch.delitem({'a': 1}, 'a')\n",
        encoding="utf-8",
    )
    metricas = analisar_arquivo_governanca(arq, eh_teste=True, raiz=tmp_path)
    assert metricas.monkeypatch_mutacao == 4
    assert metricas.unittest_mock == 0


def test_analisar_arquivo_detecta_except_silencioso_e_aceita_observavel(tmp_path: Path) -> None:
    pasta = tmp_path / "src"
    pasta.mkdir()
    arq = pasta / "servico.py"
    arq.write_text(
        "def ruim1():\n"
        "    try:\n"
        "        return 1\n"
        "    except:\n"
        "        return 0\n"
        "def ruim2():\n"
        "    try:\n"
        "        return 1\n"
        "    except (ValueError, Exception):\n"
        "        pass\n"
        "def bom_raise():\n"
        "    try:\n"
        "        return 1\n"
        "    except Exception:\n"
        "        raise\n"
        "def bom_sentry(relatar_erro_sentry, log):\n"
        "    try:\n"
        "        return 1\n"
        "    except Exception as exc:\n"
        "        relatar_erro_sentry('dsn', 'svc', 'ctx', exc)\n"
        "    try:\n"
        "        return 2\n"
        "    except BaseException as exc:\n"
        "        log.error(str(exc))\n"
        "    try:\n"
        "        return 3\n"
        "    except KeyError:\n"
        "        return 0\n",
        encoding="utf-8",
    )
    metricas = analisar_arquivo_governanca(arq, eh_teste=False, raiz=tmp_path)
    assert metricas.except_silencioso_producao == 2


def test_proibicoes_absolutas_detectam_fake_em_prod_sem_espelho_e_prefixo(tmp_path: Path) -> None:
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "ok_test.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "ruim.py").write_text(
        "import pkg.cliente_fake\nfrom pkg.outro_fake import F\n",
        encoding="utf-8",
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "cli.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_legado.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "dados").mkdir()
    (tmp_path / "dados" / "ignorado.py").write_text("import x_fake\n", encoding="utf-8")

    imports_fake = coletar_imports_fake_em_producao(tmp_path)
    assert len(imports_fake) == 2
    assert coletar_arquivos_sem_espelho_teste(tmp_path) == ["src/pkg/ruim.py"]
    assert coletar_testes_prefixo_legado(tmp_path) == ["tests/test_legado.py"]


def test_validar_governanca_zero_reporta_violacoes_e_aceita_limpo() -> None:
    erros = validar_governanca_zero(
        {
            "a_test.py": MetricasArquivoGovernanca(unittest_mock=1, monkeypatch_mutacao=2),
            "b.py": MetricasArquivoGovernanca(except_silencioso_producao=1),
            "ok.py": MetricasArquivoGovernanca(),
        }
    )
    assert len(erros) == 3
    assert validar_governanca_zero({"ok.py": MetricasArquivoGovernanca()}) == []


def test_guardiao_repositorio_governanca_absoluta() -> None:
    """Garante 100% espelhamento 1:1, zero fake em produção, zero mocks e zero except silencioso."""
    assert coletar_imports_fake_em_producao(RAIZ_REPOSITORIO) == []
    assert coletar_arquivos_sem_espelho_teste(RAIZ_REPOSITORIO) == []
    assert coletar_testes_prefixo_legado(RAIZ_REPOSITORIO) == []
    erros = validar_governanca_zero(coletar_metricas_repositorio(RAIZ_REPOSITORIO))
    assert erros == [], "Violações de governança AST detectadas:\n" + "\n".join(erros)
