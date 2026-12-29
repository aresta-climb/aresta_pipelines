# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Biblioteca de análise estática (AST) para governança arquitetural do `aresta_pipelines`.

Importada e adaptada do guardião de `aresta_db/tests/governanca_testes.py`: valida isolamento
de `*_fake.py` fora de produção, espelhamento 1:1 de `_test.py` em `src/aresta_pipelines/` e
`tests/`, ausência de prefixo legado `test_*.py`, proibição de `unittest.mock`/mocks e
`monkeypatch` mutável (`setattr`/`delattr`/`setitem`/`delitem`), e proibição de blocos
`except` amplos silenciosos em produção.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path

DIRETORIOS_IGNORADOS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tmp",
        ".agents",
        "aresta_api",
        "dados",
        "build",
        "dist",
        "htmlcov",
        "openspec",
    }
)

SIMBOLOS_MOCK: frozenset[str] = frozenset(
    {
        "MagicMock",
        "Mock",
        "AsyncMock",
        "NonCallableMock",
        "NonCallableMagicMock",
        "PropertyMock",
        "create_autospec",
    }
)

METODOS_PATCH: frozenset[str] = frozenset(
    {
        "patch",
        "patch.object",
        "patch.dict",
        "patch.multiple",
    }
)

METODOS_MONKEYPATCH_PROIBIDOS: frozenset[str] = frozenset(
    {
        "setattr",
        "delattr",
        "setitem",
        "delitem",
    }
)

METODOS_OBSERVABILIDADE_EXCEPT: frozenset[str] = frozenset(
    {
        "warning",
        "error",
        "critical",
        "exception",
        "print",
        "relatar_erro_sentry",
        "_registrar_erro",
    }
)


@dataclass(frozen=True)
class MetricasArquivoGovernanca:
    """Contadores AST de violações de governança para um arquivo Python."""

    unittest_mock: int = 0
    monkeypatch_mutacao: int = 0
    except_silencioso_producao: int = 0

    def para_dicionario_nao_zero(self) -> dict[str, int]:
        """Retorna apenas métricas com contagem estritamente positiva."""
        return {chave: valor for chave, valor in asdict(self).items() if valor > 0}


def _eh_arquivo_teste(caminho: Path) -> bool:
    return caminho.name.endswith("_test.py") or caminho.name.startswith("test_")


def _eh_arquivo_fake(caminho: Path) -> bool:
    return caminho.name.endswith("_fake.py")


def iterar_arquivos_python_repositorio(raiz: Path) -> list[Path]:
    """Retorna todos os arquivos `.py` ativos sob `raiz` (fora de `DIRETORIOS_IGNORADOS`)."""
    arquivos: list[Path] = []
    for caminho in sorted(raiz.rglob("*.py")):
        rel = caminho.relative_to(raiz)
        if any(parte in DIRETORIOS_IGNORADOS for parte in rel.parts):
            continue
        arquivos.append(caminho)
    return arquivos


def coletar_imports_fake_em_producao(raiz: Path) -> list[str]:
    """Retorna violações de módulos de produção importando bibliotecas `*_fake.py`."""
    violacoes: list[str] = []
    for caminho in iterar_arquivos_python_repositorio(raiz):
        rel = caminho.relative_to(raiz)
        if _eh_arquivo_teste(caminho) or _eh_arquivo_fake(caminho) or "tests" in rel.parts:
            continue

        arvore = ast.parse(caminho.read_text(encoding="utf-8-sig"), filename=rel.as_posix())
        for no in ast.walk(arvore):
            if isinstance(no, ast.Import):
                for alias in no.names:
                    if any(parte.endswith("_fake") for parte in alias.name.split(".")):
                        violacoes.append(f"{rel.as_posix()}:{no.lineno}: import {alias.name}")
            elif isinstance(no, ast.ImportFrom):
                modulo = no.module or ""
                partes_modulo = modulo.split(".") if modulo else []
                nomes_importados = [alias.name for alias in no.names]
                if any(parte.endswith("_fake") for parte in partes_modulo) or any(
                    nome.endswith("_fake") for nome in nomes_importados
                ):
                    violacoes.append(
                        f"{rel.as_posix()}:{no.lineno}: from {modulo} import {nomes_importados}"
                    )
    return violacoes


def coletar_arquivos_sem_espelho_teste(raiz: Path) -> list[str]:
    """Retorna módulos em `src/` e `tests/` (inclusive `*_fake.py`) sem `<nome>_test.py` no mesmo diretório."""
    arquivos = iterar_arquivos_python_repositorio(raiz)
    conjunto = {arq.relative_to(raiz).as_posix() for arq in arquivos}
    sem_espelho: list[str] = []

    for arq in arquivos:
        rel = arq.relative_to(raiz)
        if not rel.parts or rel.parts[0] not in ("src", "tests"):
            continue
        if _eh_arquivo_teste(arq) or arq.name == "__init__.py":
            continue
        esperado = (rel.parent / f"{rel.stem}_test.py").as_posix()
        if esperado not in conjunto:
            sem_espelho.append(rel.as_posix())
    return sem_espelho


def coletar_testes_prefixo_legado(raiz: Path) -> list[str]:
    """Retorna arquivos de teste usando o prefixo legado `test_*.py`."""
    return [
        arq.relative_to(raiz).as_posix()
        for arq in iterar_arquivos_python_repositorio(raiz)
        if arq.name.startswith("test_")
    ]


def _eh_except_amplo(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name) and handler.type.id in ("Exception", "BaseException"):
        return True
    if isinstance(handler.type, ast.Tuple):
        return any(
            isinstance(el, ast.Name) and el.id in ("Exception", "BaseException")
            for el in handler.type.elts
        )
    return False


def _bloco_tem_observabilidade_ou_propagacao(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for no in ast.walk(stmt):
            if isinstance(no, ast.Raise):
                return True
            if isinstance(no, ast.Call):
                if isinstance(no.func, ast.Name) and no.func.id in METODOS_OBSERVABILIDADE_EXCEPT:
                    return True
                if (
                    isinstance(no.func, ast.Attribute)
                    and no.func.attr in METODOS_OBSERVABILIDADE_EXCEPT
                ):
                    return True
    return False


def _eh_chamada_patch(texto_func: str) -> bool:
    return texto_func in METODOS_PATCH or any(
        texto_func.endswith(f".{sufixo}") for sufixo in METODOS_PATCH
    )


def analisar_arquivo_governanca(
    caminho: Path,
    *,
    eh_teste: bool,
    raiz: Path,
) -> MetricasArquivoGovernanca:
    """Analisa um arquivo Python via AST e retorna suas métricas de governança."""
    conteudo = caminho.read_text(encoding="utf-8-sig")
    rel_posix = caminho.relative_to(raiz).as_posix()
    arvore = ast.parse(conteudo, filename=rel_posix)

    unittest_mock = 0
    monkeypatch_mutacao = 0
    except_silencioso = 0

    eh_producao = not eh_teste and not _eh_arquivo_fake(caminho) and not rel_posix.startswith("tests/")

    for no in ast.walk(arvore):
        if isinstance(no, ast.Import):
            for alias in no.names:
                if (
                    alias.name == "unittest.mock"
                    or alias.name.startswith("unittest.mock.")
                    or alias.name == "mock"
                ):
                    unittest_mock += 1
        elif isinstance(no, ast.ImportFrom):
            mod = no.module or ""
            if (
                mod == "unittest.mock"
                or mod.startswith("unittest.mock.")
                or mod == "mock"
                or (mod == "unittest" and any(a.name == "mock" for a in no.names))
            ):
                unittest_mock += 1
        elif isinstance(no, (ast.FunctionDef, ast.AsyncFunctionDef)):
            todos_args = no.args.posonlyargs + no.args.args + no.args.kwonlyargs
            if any(arg.arg == "mocker" for arg in todos_args):
                unittest_mock += 1
        elif isinstance(no, ast.Call):
            fn = no.func
            if isinstance(fn, ast.Name):
                if fn.id in SIMBOLOS_MOCK or fn.id == "patch":
                    unittest_mock += 1
            elif isinstance(fn, ast.Attribute):
                texto_fn = ast.unparse(fn)
                if isinstance(fn.value, ast.Name) and fn.value.id == "monkeypatch":
                    if fn.attr in METODOS_MONKEYPATCH_PROIBIDOS:
                        monkeypatch_mutacao += 1
                elif isinstance(fn.value, ast.Name) and fn.value.id == "mocker":
                    unittest_mock += 1
                elif fn.attr in SIMBOLOS_MOCK or _eh_chamada_patch(texto_fn):
                    unittest_mock += 1
        elif (
            eh_producao
            and isinstance(no, ast.ExceptHandler)
            and _eh_except_amplo(no)
            and not _bloco_tem_observabilidade_ou_propagacao(no.body)
        ):
            except_silencioso += 1

    return MetricasArquivoGovernanca(
        unittest_mock=unittest_mock,
        monkeypatch_mutacao=monkeypatch_mutacao,
        except_silencioso_producao=except_silencioso,
    )


def coletar_metricas_repositorio(raiz: Path) -> dict[str, MetricasArquivoGovernanca]:
    """Coleta as métricas de governança AST de todos os arquivos Python do repositório."""
    resultado: dict[str, MetricasArquivoGovernanca] = {}
    for caminho in iterar_arquivos_python_repositorio(raiz):
        rel_posix = caminho.relative_to(raiz).as_posix()
        resultado[rel_posix] = analisar_arquivo_governanca(
            caminho,
            eh_teste=_eh_arquivo_teste(caminho),
            raiz=raiz,
        )
    return resultado


def validar_governanca_zero(medido: dict[str, MetricasArquivoGovernanca]) -> list[str]:
    """Valida tolerância zero em todas as métricas AST de governança da suíte."""
    orientacoes: dict[str, str] = {
        "unittest_mock": "use implementações reais ou Fakes determinísticos (*_fake.py).",
        "monkeypatch_mutacao": "use injeção de dependência explícita ou Fake determinístico (*_fake.py).",
        "except_silencioso_producao": "registre observabilidade explícita (relatar_erro_sentry/log) ou propague fail-fast.",
    }
    violacoes: list[str] = []
    for caminho in sorted(medido):
        for metrica, valor in sorted(medido[caminho].para_dicionario_nao_zero().items()):
            violacoes.append(
                f"[Proibição absoluta] {caminho} ({metrica}): encontrado {valor} — {orientacoes[metrica]}"
            )
    return violacoes
