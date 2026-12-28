# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Cliente R2 determinístico em memória para testes (`test-only`)."""

from __future__ import annotations


class ClienteR2Fake:
    """Implementação em memória de `InterfaceClienteR2` com simulação determinística de falhas."""

    def __init__(self) -> None:
        self.objetos: dict[str, tuple[bytes, str]] = {}
        self.falhas_publicacao: dict[str, int] = {}

    def programar_falha_publicacao(self, chave: str, vezes: int = 1) -> None:
        """Programa falhas de `RuntimeError` nas próximas `vezes` chamadas de `publicar_objeto`."""
        self.falhas_publicacao[chave] = vezes

    def baixar_objeto(self, chave: str) -> bytes | None:
        """Retorna os bytes armazenados em `chave` ou `None` se ausente."""
        item = self.objetos.get(chave)
        return item[0] if item is not None else None

    def publicar_objeto(
        self,
        chave: str,
        corpo: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Armazena `corpo` em memória ou lança erro programado."""
        restantes = self.falhas_publicacao.get(chave, 0)
        if restantes > 0:
            self.falhas_publicacao[chave] = restantes - 1
            raise RuntimeError(f"Falha simulada ao publicar '{chave}' no R2.")
        self.objetos[chave] = (bytes(corpo), content_type)

    def listar_chaves(self, prefixo: str = "") -> list[str]:
        """Retorna todas as chaves armazenadas começando com `prefixo` em ordem lexicográfica."""
        return sorted(k for k in self.objetos if k.startswith(prefixo))
