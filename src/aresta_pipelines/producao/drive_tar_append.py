# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Empacotador/append POSIX `ustar` (100% compatível com `aresta_backend`) e cliente Google Drive v3.

Permite que observações tardias (como o UCSB CHIRPS Preliminary, que chega 5–15 dias depois)
sejam gravadas na **data real da observação**:
- Se o dia ainda não foi fechado no arquivo frio (`< D-2`): grava normalmente no R2 em `v2/observacoes/...`.
- Se o dia já foi empacotado no Google Drive (`>= D-2`): baixa `observacoes_AAAA-MM-DD.tar`
  (~10–20 MB), realiza **append POSIX `ustar`** em memória (preservando os offsets exatos de todas
  as entradas existentes!), envia a revisão atualizada validando `sha256Checksum` e atualiza
  `indice_AAAA-MM-DD.json` tanto no Drive quanto em `v2/meta/indices_frio/` no R2 (além de
  gravar a cópia quente no R2 se o dia ainda estiver dentro da janela de 14 dias).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol
from urllib.parse import quote

import httpx

from aresta_api.openapi.generated.python.clima_dinamico import (
    EntradaTarArquivoFrio,
    IndiceTarArquivoFrio,
    PacoteTarArquivoFrio,
)
from aresta_pipelines.producao.r2_sigv4 import (
    InterfaceClienteR2,
    calcular_sha256_hex,
    ler_json_r2,
    salvar_json_r2,
)

TAMANHO_BLOCO_TAR = 512
LIMITE_NAME_USTAR = 100
LIMITE_PREFIX_USTAR = 155
URL_OAUTH_TOKEN_GOOGLE = "https://oauth2.googleapis.com/token"
URL_BASE_DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
URL_BASE_DRIVE_UPLOAD_V3 = "https://www.googleapis.com/upload/drive/v3"
MIME_PASTA_DRIVE = "application/vnd.google-apps.folder"
PREFIXO_INDICES_FRIO_R2 = "v2/meta/indices_frio"
JANELA_QUENTE_R2_DIAS = 14


class InterfaceClienteDrive(Protocol):
    """Contrato mínimo da camada fria no Google Drive (OAuth 2.0 `drive.file`)."""

    def garantir_pasta(self, pasta_pai_id: str, segmentos: tuple[str, ...] | list[str]) -> str: ...

    def buscar_arquivo_por_nome(self, pasta_pai_id: str, nome: str) -> dict[str, object] | None: ...

    def baixar_arquivo(self, file_id: str) -> bytes: ...

    def enviar_ou_atualizar_arquivo(
        self,
        pasta_pai_id: str,
        nome_arquivo: str,
        content_type: str,
        dados: bytes,
        sha256_esperado: str,
        file_id_existente: str | None = None,
    ) -> dict[str, object]: ...


@dataclass(frozen=True)
class ResultadoAppendTar:
    """Resultado determinístico do append POSIX `ustar`."""

    bytes_tar: bytes
    tamanho_bytes: int
    sha256: str
    entradas: list[EntradaTarArquivoFrio]
    ja_existia: bool


def _alinhar_512(tamanho: int) -> int:
    resto = tamanho % TAMANHO_BLOCO_TAR
    return tamanho if resto == 0 else tamanho + (TAMANHO_BLOCO_TAR - resto)


def _dividir_caminho_ustar(caminho: str) -> tuple[bytes, bytes]:
    if not caminho or caminho.startswith("/") or "\\" in caminho or "\0" in caminho:
        raise ValueError(f"Caminho inválido para entrada TAR POSIX ustar: '{caminho}'.")
    segmentos = caminho.split("/")
    if any(s in ("", ".", "..") for s in segmentos):
        raise ValueError(f"Caminho inseguro para entrada TAR POSIX ustar: '{caminho}'.")

    total = caminho.encode("utf-8")
    if len(total) <= LIMITE_NAME_USTAR:
        return b"", total

    for idx in range(len(caminho) - 1, 0, -1):
        if caminho[idx] != "/":
            continue
        pref = caminho[:idx].encode("utf-8")
        nome = caminho[idx + 1 :].encode("utf-8")
        if len(pref) <= LIMITE_PREFIX_USTAR and len(nome) <= LIMITE_NAME_USTAR:
            return pref, nome
    raise ValueError(f"Caminho excede limite POSIX ustar (prefix<=155B, name<=100B): '{caminho}'.")


def _escrever_octal(bloco: bytearray, offset: int, largura: int, valor: int) -> None:
    digitos = largura - 1
    texto = format(max(0, int(valor)), f"0{digitos}o").encode("ascii")
    bloco[offset : offset + digitos] = texto
    bloco[offset + digitos] = 0


def _construir_cabecalho_ustar(caminho: str, tamanho_bytes: int, mtime_segundos: int) -> bytes:
    pref, nome = _dividir_caminho_ustar(caminho)
    bloco = bytearray(TAMANHO_BLOCO_TAR)
    bloco[0 : len(nome)] = nome
    _escrever_octal(bloco, 100, 8, 0o644)
    _escrever_octal(bloco, 108, 8, 0)
    _escrever_octal(bloco, 116, 8, 0)
    _escrever_octal(bloco, 124, 12, tamanho_bytes)
    _escrever_octal(bloco, 136, 12, mtime_segundos)
    bloco[148:156] = b" " * 8
    bloco[156] = ord("0")
    bloco[257:263] = b"ustar\0"
    bloco[263:265] = b"00"
    bloco[265:271] = b"aresta"
    bloco[297:303] = b"aresta"
    if pref:
        bloco[345 : 345 + len(pref)] = pref

    soma = sum(bloco)
    chk = format(soma, "06o").encode("ascii")
    bloco[148:154] = chk
    bloco[154] = 0
    bloco[155] = 0x20
    return bytes(bloco)


def inspecionar_entradas_tar_ustar(bytes_tar: bytes) -> tuple[list[EntradaTarArquivoFrio], int]:
    """Lê todas as entradas de um `.tar` POSIX `ustar` validando checksums e retorna `(entradas, cursor_fim)`."""
    if len(bytes_tar) == 0 or len(bytes_tar) % TAMANHO_BLOCO_TAR != 0:
        raise ValueError(
            f"Arquivo TAR inválido: tamanho {len(bytes_tar)} não é múltiplo positivo de 512 bytes."
        )
    entradas: list[EntradaTarArquivoFrio] = []
    cursor = 0
    while cursor + TAMANHO_BLOCO_TAR <= len(bytes_tar):
        cab = bytes_tar[cursor : cursor + TAMANHO_BLOCO_TAR]
        if cab == b"\x00" * TAMANHO_BLOCO_TAR:
            break
        chk_txt = cab[148:156].split(b"\x00", 1)[0].strip().decode("ascii")
        chk_esp = int(chk_txt, 8)
        soma_real = sum(cab[:148]) + 8 * 0x20 + sum(cab[156:])
        if soma_real != chk_esp:
            raise ValueError(
                f"Checksum TAR inválido no offset {cursor}: esperado {chk_esp}, real {soma_real}."
            )
        nome = cab[0:LIMITE_NAME_USTAR].split(b"\x00", 1)[0].decode("utf-8")
        pref = cab[345 : 345 + LIMITE_PREFIX_USTAR].split(b"\x00", 1)[0].decode("utf-8")
        caminho = f"{pref}/{nome}" if pref else nome
        tam_txt = cab[124:136].split(b"\x00", 1)[0].strip().decode("ascii")
        tamanho = int(tam_txt, 8)
        offset_dados = cursor + TAMANHO_BLOCO_TAR
        fim_alinhado = offset_dados + _alinhar_512(tamanho)
        if fim_alinhado > len(bytes_tar):
            raise ValueError(f"Entrada TAR '{caminho}' truncada (tamanho={tamanho}).")
        entradas.append(
            {
                "caminho": caminho,
                "offset_dados": offset_dados,
                "tamanho_bytes": tamanho,
            }
        )
        cursor = fim_alinhado
    return entradas, cursor


def anexar_entrada_tar_ustar(
    bytes_tar_existente: bytes | None,
    caminho: str,
    conteudo: bytes,
    mtime_segundos: int = 0,
) -> ResultadoAppendTar:
    """Anexa uma entrada ao final de um `.tar` POSIX `ustar` (ou cria novo) sem alterar offsets prévios."""
    if bytes_tar_existente is not None:
        entradas_prev, cursor_fim = inspecionar_entradas_tar_ustar(bytes_tar_existente)
        if any(e["caminho"] == caminho for e in entradas_prev):
            return ResultadoAppendTar(
                bytes_tar=bytes_tar_existente,
                tamanho_bytes=len(bytes_tar_existente),
                sha256=calcular_sha256_hex(bytes_tar_existente),
                entradas=entradas_prev,
                ja_existia=True,
            )
        prefixo_dados = bytes_tar_existente[:cursor_fim]
    else:
        entradas_prev = []
        cursor_fim = 0
        prefixo_dados = b""

    cab = _construir_cabecalho_ustar(caminho, len(conteudo), mtime_segundos)
    pad = _alinhar_512(len(conteudo)) - len(conteudo)
    offset_novo = cursor_fim + TAMANHO_BLOCO_TAR
    novo_tar = prefixo_dados + cab + conteudo + (b"\x00" * pad) + (b"\x00" * (TAMANHO_BLOCO_TAR * 2))

    entradas_finais = [
        *entradas_prev,
        EntradaTarArquivoFrio(
            caminho=caminho,
            offset_dados=offset_novo,
            tamanho_bytes=len(conteudo),
        ),
    ]
    return ResultadoAppendTar(
        bytes_tar=novo_tar,
        tamanho_bytes=len(novo_tar),
        sha256=calcular_sha256_hex(novo_tar),
        entradas=entradas_finais,
        ja_existia=False,
    )


def chave_indice_frio_r2(data_utc: date) -> str:
    """Retorna a chave canônica `v2/meta/indices_frio/ano=AAAA/mes=MM/indice_AAAA-MM-DD.json`."""
    return (
        f"{PREFIXO_INDICES_FRIO_R2}/ano={data_utc.year:04d}/mes={data_utc.month:02d}/"
        f"indice_{data_utc.isoformat()}.json"
    )


def publicar_observacao_tardia_com_append_tar(
    cliente_r2: InterfaceClienteR2,
    cliente_drive: InterfaceClienteDrive | None,
    pasta_raiz_drive_id: str | None,
    data_utc: date,
    chave_r2: str,
    conteudo: bytes,
    content_type: str = "application/octet-stream",
    agora: datetime | None = None,
) -> dict[str, object]:
    """Publica uma observação (ex.: CHIRPS) na data real — gravando no R2 ou dando append no `.tar` do Drive."""
    agora_dt = agora or datetime.now(tz=UTC)
    chave_idx = chave_indice_frio_r2(data_utc)
    indice_bruto = ler_json_r2(cliente_r2, chave_idx)

    # Dia ainda aberto (< D-2, sem índice frio): basta gravar no R2 normalmente!
    if indice_bruto is None:
        cliente_r2.publicar_objeto(chave_r2, conteudo, content_type=content_type)
        return {"status": "publicado_r2_aberto", "data_utc": data_utc.isoformat(), "chave": chave_r2}

    if cliente_drive is None or not pasta_raiz_drive_id:
        raise RuntimeError(
            f"Dia {data_utc.isoformat()} já fechado no arquivo frio, mas credenciais do Google Drive não foram configuradas."
        )

    indice: IndiceTarArquivoFrio = indice_bruto  # type: ignore[assignment]
    pacotes = indice.get("pacotes", {})
    pct_obs = pacotes.get("observacoes")

    # Idempotência rápida pelo índice
    if pct_obs and any(e["caminho"] == chave_r2 for e in pct_obs.get("entradas", [])):
        return {"status": "ja_indexado_drive", "data_utc": data_utc.isoformat(), "chave": chave_r2}

    pasta_mes_id = cliente_drive.garantir_pasta(
        pasta_raiz_drive_id,
        ["v2", f"ano={data_utc.year:04d}", f"mes={data_utc.month:02d}"],
    )

    nome_tar = f"observacoes_{data_utc.isoformat()}.tar"
    tar_existente: bytes | None = None
    file_id_tar: str | None = None
    if pct_obs:
        file_id_tar = str(pct_obs["drive_file_id"])
        tar_existente = cliente_drive.baixar_arquivo(file_id_tar)

    mtime_s = int(datetime(data_utc.year, data_utc.month, data_utc.day, tzinfo=UTC).timestamp())
    res_tar = anexar_entrada_tar_ustar(tar_existente, chave_r2, conteudo, mtime_segundos=mtime_s)

    meta_tar = cliente_drive.enviar_ou_atualizar_arquivo(
        pasta_pai_id=pasta_mes_id,
        nome_arquivo=nome_tar,
        content_type="application/x-tar",
        dados=res_tar.bytes_tar,
        sha256_esperado=res_tar.sha256,
        file_id_existente=file_id_tar,
    )

    pacotes["observacoes"] = PacoteTarArquivoFrio(
        drive_file_id=str(meta_tar["id"]),
        nome_arquivo=nome_tar,
        tamanho_bytes=res_tar.tamanho_bytes,
        sha256=res_tar.sha256,
        entradas=res_tar.entradas,
    )
    indice["gerado_em"] = agora_dt.isoformat()
    indice["pacotes"] = pacotes

    bytes_idx = json.dumps(indice, indent=2, ensure_ascii=False).encode("utf-8")
    sha_idx = calcular_sha256_hex(bytes_idx)
    nome_idx = f"indice_{data_utc.isoformat()}.json"
    meta_idx_existente = cliente_drive.buscar_arquivo_por_nome(pasta_mes_id, nome_idx)
    cliente_drive.enviar_ou_atualizar_arquivo(
        pasta_pai_id=pasta_mes_id,
        nome_arquivo=nome_idx,
        content_type="application/json",
        dados=bytes_idx,
        sha256_esperado=sha_idx,
        file_id_existente=str(meta_idx_existente["id"]) if meta_idx_existente else None,
    )
    salvar_json_r2(cliente_r2, chave_idx, indice)  # type: ignore[arg-type]

    # Se o dia ainda está na janela quente (< 14d), mantém paridade também no R2
    limite_quente = agora_dt.date() - timedelta(days=JANELA_QUENTE_R2_DIAS)
    gravou_r2_quente = False
    if data_utc > limite_quente:
        cliente_r2.publicar_objeto(chave_r2, conteudo, content_type=content_type)
        gravou_r2_quente = True

    return {
        "status": "append_tar_drive",
        "data_utc": data_utc.isoformat(),
        "chave": chave_r2,
        "gravou_r2_quente": gravou_r2_quente,
        "tamanho_tar_bytes": res_tar.tamanho_bytes,
    }


def _escapar_query_drive(valor: str) -> str:
    return valor.replace("\\", "\\\\").replace("'", "\\'")


class ClienteGoogleDriveOAuth:
    """Cliente OAuth 2.0 (`refresh_token`) para a Google Drive API v3 com verificação SHA-256."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        url_token_oauth: str = URL_OAUTH_TOKEN_GOOGLE,
        url_base_api: str = URL_BASE_DRIVE_API_V3,
        url_base_upload: str = URL_BASE_DRIVE_UPLOAD_V3,
        timeout_s: float = 60.0,
        relogio: Callable[[], datetime] | None = None,
    ) -> None:
        cid, csec, rtok = client_id.strip(), client_secret.strip(), refresh_token.strip()
        if not cid or not csec or not rtok:
            raise ValueError("Credenciais OAuth 2.0 do Google Drive incompletas.")
        self._client_id = cid
        self._client_secret = csec
        self._refresh_token = rtok
        self._url_token = url_token_oauth.rstrip("/")
        self._url_api = url_base_api.rstrip("/")
        self._url_upload = url_base_upload.rstrip("/")
        self._timeout_s = timeout_s
        self._relogio = relogio or (lambda: datetime.now(tz=UTC))
        self._token_cache: tuple[str, float] | None = None

    def _obter_access_token(self) -> str:
        agora_ts = self._relogio().timestamp()
        if self._token_cache and agora_ts < self._token_cache[1] - 60.0:
            return self._token_cache[0]
        with httpx.Client(timeout=self._timeout_s) as cli:
            resp = cli.post(
                self._url_token,
                data={
                    "grant_type": "refresh_token",
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": self._refresh_token,
                },
            )
            resp.raise_for_status()
            dados = resp.json()
        token = str(dados["access_token"])
        expira_em = agora_ts + float(dados["expires_in"])
        self._token_cache = (token, expira_em)
        return token

    def _headers_auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._obter_access_token()}"}

    def _buscar_item(self, pasta_pai_id: str, nome: str, eh_pasta: bool) -> dict[str, object] | None:
        op_mime = "=" if eh_pasta else "!="
        q = (
            f"'{_escapar_query_drive(pasta_pai_id)}' in parents and "
            f"name = '{_escapar_query_drive(nome)}' and "
            f"mimeType {op_mime} '{MIME_PASTA_DRIVE}' and trashed = false"
        )
        url = (
            f"{self._url_api}/files?q={quote(q, safe='')}"
            "&fields=files(id,name,size,sha256Checksum)&pageSize=5"
        )
        with httpx.Client(timeout=self._timeout_s) as cli:
            resp = cli.get(url, headers=self._headers_auth())
            resp.raise_for_status()
            arquivos = resp.json().get("files", [])
        if not arquivos:
            return None
        arq = arquivos[0]
        return {
            "id": str(arq["id"]),
            "name": str(arq["name"]),
            "tamanho_bytes": int(arq.get("size", 0)),
            "sha256_checksum": str(arq.get("sha256Checksum", "")).lower() or None,
        }

    def garantir_pasta(self, pasta_pai_id: str, segmentos: tuple[str, ...] | list[str]) -> str:
        """Cria recursivamente a hierarquia de pastas sob `pasta_pai_id`."""
        atual = pasta_pai_id
        for seg in segmentos:
            encontrada = self._buscar_item(atual, seg, eh_pasta=True)
            if encontrada is not None:
                atual = str(encontrada["id"])
                continue
            with httpx.Client(timeout=self._timeout_s) as cli:
                resp = cli.post(
                    f"{self._url_api}/files?fields=id,name",
                    headers={**self._headers_auth(), "Content-Type": "application/json"},
                    json={"name": seg, "mimeType": MIME_PASTA_DRIVE, "parents": [atual]},
                )
                resp.raise_for_status()
                atual = str(resp.json()["id"])
        return atual

    def buscar_arquivo_por_nome(self, pasta_pai_id: str, nome: str) -> dict[str, object] | None:
        """Busca arquivo ativo não-pasta por nome exato dentro de `pasta_pai_id`."""
        return self._buscar_item(pasta_pai_id, nome, eh_pasta=False)

    def baixar_arquivo(self, file_id: str) -> bytes:
        """Baixa o conteúdo binário completo (`alt=media`) de um arquivo no Drive."""
        with httpx.Client(timeout=self._timeout_s) as cli:
            resp = cli.get(
                f"{self._url_api}/files/{quote(file_id, safe='')}?alt=media",
                headers=self._headers_auth(),
            )
            resp.raise_for_status()
            return resp.content

    def enviar_ou_atualizar_arquivo(
        self,
        pasta_pai_id: str,
        nome_arquivo: str,
        content_type: str,
        dados: bytes,
        sha256_esperado: str,
        file_id_existente: str | None = None,
    ) -> dict[str, object]:
        """Envia (`POST`) ou atualiza (`PATCH`) um arquivo via upload resumable validando `sha256Checksum`."""
        if file_id_existente:
            url_init = (
                f"{self._url_upload}/files/{quote(file_id_existente, safe='')}"
                "?uploadType=resumable&fields=id,name,size,sha256Checksum"
            )
            metodo_init = "PATCH"
            meta_json: dict[str, object] = {"name": nome_arquivo}
        else:
            url_init = (
                f"{self._url_upload}/files?uploadType=resumable&fields=id,name,size,sha256Checksum"
            )
            metodo_init = "POST"
            meta_json = {"name": nome_arquivo, "parents": [pasta_pai_id]}

        with httpx.Client(timeout=self._timeout_s) as cli:
            r_init = cli.request(
                metodo_init,
                url_init,
                headers={
                    **self._headers_auth(),
                    "Content-Type": "application/json; charset=UTF-8",
                    "X-Upload-Content-Type": content_type,
                    "X-Upload-Content-Length": str(len(dados)),
                },
                json=meta_json,
            )
            r_init.raise_for_status()
            url_sessao = r_init.headers["Location"]

            r_put = cli.put(
                url_sessao,
                headers={
                    "Content-Type": content_type,
                    "Content-Length": str(len(dados)),
                },
                content=dados,
            )
            r_put.raise_for_status()
            arq = r_put.json()

        sha_remoto = str(arq.get("sha256Checksum", "")).lower()
        if sha_remoto != sha256_esperado.lower():
            raise ValueError(
                f"SHA-256 divergente confirmado pelo Drive para '{nome_arquivo}': "
                f"esperado={sha256_esperado}, remoto={sha_remoto}."
            )
        return {
            "id": str(arq["id"]),
            "name": str(arq["name"]),
            "tamanho_bytes": int(arq.get("size", len(dados))),
            "sha256_checksum": sha_remoto,
        }
