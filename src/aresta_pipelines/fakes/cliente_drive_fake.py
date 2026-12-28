# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Cliente Google Drive determinístico em memória para testes (`test-only`)."""

from __future__ import annotations

from dataclasses import dataclass

from aresta_pipelines.producao.r2_sigv4 import calcular_sha256_hex


@dataclass
class ArquivoDriveMemoria:
    """Representação interna em memória de um arquivo ou pasta no Drive Fake."""

    file_id: str
    pasta_pai_id: str
    nome: str
    content_type: str
    conteudo: bytes
    eh_pasta: bool = False


class ClienteDriveFake:
    """Fake em memória compatível com `InterfaceClienteDrive` (com verificação de SHA-256)."""

    def __init__(self, pasta_raiz_id: str = "raiz_drive") -> None:
        self._seq = 0
        self.pasta_raiz_id = pasta_raiz_id
        self._por_id: dict[str, ArquivoDriveMemoria] = {}

    def _proximo_id(self, prefixo: str) -> str:
        self._seq += 1
        return f"{prefixo}_{self._seq}"

    def garantir_pasta(self, pasta_pai_id: str, segmentos: tuple[str, ...] | list[str]) -> str:
        """Cria ou retorna o ID da árvore de pastas sob `pasta_pai_id`."""
        atual = pasta_pai_id
        for seg in segmentos:
            existente = next(
                (
                    a
                    for a in self._por_id.values()
                    if a.eh_pasta and a.pasta_pai_id == atual and a.nome == seg
                ),
                None,
            )
            if existente is not None:
                atual = existente.file_id
            else:
                novo_id = self._proximo_id("pasta")
                self._por_id[novo_id] = ArquivoDriveMemoria(
                    file_id=novo_id,
                    pasta_pai_id=atual,
                    nome=seg,
                    content_type="application/vnd.google-apps.folder",
                    conteudo=b"",
                    eh_pasta=True,
                )
                atual = novo_id
        return atual

    def buscar_arquivo_por_nome(self, pasta_pai_id: str, nome: str) -> dict[str, object] | None:
        """Retorna metadados do arquivo ativo ou `None` se inexistente."""
        arq = next(
            (
                a
                for a in self._por_id.values()
                if not a.eh_pasta and a.pasta_pai_id == pasta_pai_id and a.nome == nome
            ),
            None,
        )
        if arq is None:
            return None
        return {
            "id": arq.file_id,
            "name": arq.nome,
            "tamanho_bytes": len(arq.conteudo),
            "sha256_checksum": calcular_sha256_hex(arq.conteudo),
        }

    def baixar_arquivo(self, file_id: str) -> bytes:
        """Baixa os bytes completos de `file_id`."""
        arq = self._por_id.get(file_id)
        if arq is None or arq.eh_pasta:
            raise FileNotFoundError(f"Arquivo Drive '{file_id}' não encontrado.")
        return arq.conteudo

    def enviar_ou_atualizar_arquivo(
        self,
        pasta_pai_id: str,
        nome_arquivo: str,
        content_type: str,
        dados: bytes,
        sha256_esperado: str,
        file_id_existente: str | None = None,
    ) -> dict[str, object]:
        """Cria ou atualiza um arquivo verificando o `sha256_esperado`."""
        sha_real = calcular_sha256_hex(dados)
        if sha_real != sha256_esperado.lower():
            raise ValueError(
                f"SHA-256 divergente no upload fake: esperado={sha256_esperado}, real={sha_real}."
            )
        if file_id_existente is not None:
            if file_id_existente not in self._por_id:
                raise FileNotFoundError(f"Arquivo Drive '{file_id_existente}' não encontrado.")
            alvo = self._por_id[file_id_existente]
            alvo.conteudo = bytes(dados)
            alvo.content_type = content_type
            fid = file_id_existente
        else:
            fid = self._proximo_id("arq")
            self._por_id[fid] = ArquivoDriveMemoria(
                file_id=fid,
                pasta_pai_id=pasta_pai_id,
                nome=nome_arquivo,
                content_type=content_type,
                conteudo=bytes(dados),
            )
        return {
            "id": fid,
            "name": nome_arquivo,
            "tamanho_bytes": len(dados),
            "sha256_checksum": sha_real,
        }
