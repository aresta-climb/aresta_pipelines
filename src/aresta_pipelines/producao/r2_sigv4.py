# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Cliente S3 SigV4 para o Cloudflare R2 privado (`aresta-clima-historico`) e relator Sentry HTTPS."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import traceback
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol
from urllib.parse import quote, urlparse

import httpx

BUCKET_HISTORICO_PADRAO = "aresta-clima-historico"
CHAVE_ESTADO_COLETA_ESTENDIDA = "v2/meta/estado_coleta_estendida.json"
CHAVE_ESTADO_COLETA_ABI = "v2/meta/estado_coleta_abi.json"
CHAVE_ESTADO_COLETA_CPTEC = "v2/meta/estado_coleta_cptec.json"


class InterfaceClienteR2(Protocol):
    """Contrato mínimo de armazenamento de objetos para o Data Lake v2 no R2."""

    def baixar_objeto(self, chave: str) -> bytes | None: ...

    def publicar_objeto(
        self,
        chave: str,
        corpo: bytes,
        content_type: str = "application/octet-stream",
    ) -> None: ...


def calcular_sha256_hex(dados: bytes) -> str:
    """Retorna o digest SHA-256 em hexadecimal minúsculo."""
    return hashlib.sha256(dados).hexdigest()


def _assinar_hmac(chave: bytes, msg: str) -> bytes:
    return hmac.new(chave, msg.encode("utf-8"), hashlib.sha256).digest()


def _gerar_cabecalhos_sigv4(
    metodo: str,
    host: str,
    caminho_canonico: str,
    corpo: bytes,
    access_key_id: str,
    secret_access_key: str,
    agora: datetime,
    content_type: str | None = None,
) -> dict[str, str]:
    """Gera cabeçalhos de assinatura AWS Signature Version 4 (`auto`/`s3`) para Cloudflare R2."""
    amz_date = agora.strftime("%Y%m%dT%H%M%SZ")
    data_curta = agora.strftime("%Y%m%d")
    payload_hash = calcular_sha256_hex(corpo)

    cabecalhos_assinados: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if content_type:
        cabecalhos_assinados["content-type"] = content_type

    chaves_ord = sorted(cabecalhos_assinados.keys())
    headers_canon = "".join(f"{k}:{cabecalhos_assinados[k]}\n" for k in chaves_ord)
    signed_headers = ";".join(chaves_ord)

    req_canon = "\n".join(
        [metodo.upper(), caminho_canonico, "", headers_canon, signed_headers, payload_hash]
    )
    escopo = f"{data_curta}/auto/s3/aws4_request"
    string_to_sign = "\n".join(
        ["AWS4-HMAC-SHA256", amz_date, escopo, calcular_sha256_hex(req_canon.encode("utf-8"))]
    )

    k_date = _assinar_hmac(f"AWS4{secret_access_key}".encode(), data_curta)
    k_region = _assinar_hmac(k_date, "auto")
    k_service = _assinar_hmac(k_region, "s3")
    k_signing = _assinar_hmac(k_service, "aws4_request")
    assinatura = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    saida = {
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
        "Authorization": (
            f"AWS4-HMAC-SHA256 Credential={access_key_id}/{escopo}, "
            f"SignedHeaders={signed_headers}, Signature={assinatura}"
        ),
    }
    if content_type:
        saida["Content-Type"] = content_type
    return saida


class ClienteR2SigV4:
    """Cliente síncrono autenticado via AWS SigV4 para o bucket Cloudflare R2 privado."""

    def __init__(
        self,
        account_id: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str = BUCKET_HISTORICO_PADRAO,
        endpoint_base: str | None = None,
        relogio: Callable[[], datetime] | None = None,
        timeout_s: float = 60.0,
        atraso_retry_s: float = 0.5,
    ) -> None:
        acc = account_id.strip()
        ak = access_key_id.strip()
        sk = secret_access_key.strip()
        if not acc or not ak or not sk:
            raise ValueError(
                "Credenciais R2 incompletas (R2_DINAMICO_ACCOUNT_ID, ACCESS_KEY_ID, SECRET_ACCESS_KEY)."
            )
        self._access_key_id = ak
        self._secret_access_key = sk
        self.bucket = bucket.strip() or BUCKET_HISTORICO_PADRAO
        self._endpoint = (
            endpoint_base.rstrip("/")
            if endpoint_base
            else f"https://{acc}.r2.cloudflarestorage.com"
        )
        self._host = urlparse(self._endpoint).netloc
        self._relogio = relogio or (lambda: datetime.now(tz=UTC))
        self._timeout_s = timeout_s
        self._atraso_retry_s = atraso_retry_s

    def _caminho_canonico(self, chave: str) -> str:
        chave_limpa = chave.lstrip("/")
        codificada = "/".join(quote(seg, safe="-_.~") for seg in chave_limpa.split("/"))
        return f"/{self.bucket}/{codificada}"

    def baixar_objeto(self, chave: str) -> bytes | None:
        """Baixa um objeto do R2 retornando `None` em `404` e falhando Fail-Fast em erros HTTP."""
        caminho = self._caminho_canonico(chave)
        cabecalhos = _gerar_cabecalhos_sigv4(
            "GET",
            self._host,
            caminho,
            b"",
            self._access_key_id,
            self._secret_access_key,
            self._relogio(),
        )
        with httpx.Client(timeout=self._timeout_s) as cli:
            resp = cli.get(f"{self._endpoint}{caminho}", headers=cabecalhos)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.content

    def publicar_objeto(
        self,
        chave: str,
        corpo: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Publica um objeto no R2 via `PUT` assinado com retry automático para falhas transitórias."""
        caminho = self._caminho_canonico(chave)
        cabecalhos = _gerar_cabecalhos_sigv4(
            "PUT",
            self._host,
            caminho,
            corpo,
            self._access_key_id,
            self._secret_access_key,
            self._relogio(),
            content_type=content_type,
        )
        with httpx.Client(
            timeout=self._timeout_s, transport=httpx.HTTPTransport(retries=3)
        ) as cli:
            resp = cli.put(f"{self._endpoint}{caminho}", headers=cabecalhos, content=corpo)
            resp.raise_for_status()


def ler_json_r2(cliente: InterfaceClienteR2, chave: str) -> dict[str, object] | None:
    """Lê e desserializa um JSON UTF-8 do R2 (retorna `None` se a chave não existir)."""
    bruto = cliente.baixar_objeto(chave)
    if bruto is None:
        return None
    return json.loads(bruto.decode("utf-8"))


def salvar_json_r2(cliente: InterfaceClienteR2, chave: str, dados: dict[str, object]) -> None:
    """Serializa e grava um JSON UTF-8 no R2."""
    corpo = json.dumps(dados, indent=2, ensure_ascii=False).encode("utf-8")
    cliente.publicar_objeto(chave, corpo, content_type="application/json; charset=utf-8")


def resolver_ambiente_sentry() -> str:
    """Resolve o ambiente Sentry (`SENTRY_ENVIRONMENT`, ou `producao` no GitHub Actions, senão `dev`)."""
    explicito = os.environ.get("SENTRY_ENVIRONMENT", "").strip()
    if explicito:
        return explicito
    if os.environ.get("GITHUB_ACTIONS", "").strip().lower() == "true":
        return "producao"
    return "dev"


def relatar_erro_sentry(
    dsn: str | None,
    servico: str,
    contexto: str,
    erro: BaseException,
    tags: dict[str, str] | None = None,
    timeout_s: float = 10.0,
    *,
    ambiente: str | None = None,
    nivel: str = "error",
    git_sha: str | None = None,
) -> bool:
    """Envia um evento de erro ao Sentry via Envelope HTTPS direto com ambiente, git_sha e stacktrace."""
    dsn_limpo = (dsn or "").strip()
    if not dsn_limpo:
        return False
    parsed = urlparse(dsn_limpo)
    if not parsed.scheme or not parsed.hostname or not parsed.username:
        raise ValueError("DSN do Sentry inválido.")
    projeto_id = parsed.path.strip("/").split("/")[-1]
    porta = f":{parsed.port}" if parsed.port else ""
    url_envelope = f"{parsed.scheme}://{parsed.hostname}{porta}/api/{projeto_id}/envelope/"

    ambiente_efetivo = (ambiente or "").strip() or resolver_ambiente_sentry()
    sha_efetivo = (git_sha if git_sha is not None else os.environ.get("GITHUB_SHA", "")).strip()
    tags_finais: dict[str, str] = {
        "service": "aresta_pipelines",
        "servico": servico,
        "contexto": contexto,
        **(tags or {}),
    }
    if sha_efetivo:
        tags_finais["git_sha"] = sha_efetivo

    excecao_item: dict[str, object] = {
        "type": type(erro).__name__,
        "value": str(erro)[:500],
    }
    if erro.__traceback__ is not None:
        frames = [
            {
                "filename": f.filename,
                "function": f.name,
                "lineno": f.lineno,
                "context_line": f.line or "",
            }
            for f in traceback.extract_tb(erro.__traceback__)
        ]
        excecao_item["stacktrace"] = {"frames": frames}

    evento_id = uuid.uuid4().hex
    agora_iso = datetime.now(tz=UTC).isoformat()
    cab_env = json.dumps({"event_id": evento_id, "dsn": dsn_limpo, "sent_at": agora_iso})
    payload = json.dumps(
        {
            "event_id": evento_id,
            "timestamp": agora_iso,
            "level": nivel,
            "environment": ambiente_efetivo,
            "platform": "python",
            "server_name": servico,
            "tags": tags_finais,
            "exception": {"values": [excecao_item]},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    cab_item = json.dumps({"type": "event", "length": len(payload)})
    envelope = f"{cab_env}\n{cab_item}\n".encode() + payload + b"\n"

    with httpx.Client(timeout=timeout_s) as cli:
        resp = cli.post(
            url_envelope,
            content=envelope,
            headers={
                "Content-Type": "application/x-sentry-envelope",
                "X-Sentry-Auth": (
                    f"Sentry sentry_version=7, sentry_client=aresta-pipelines/1.0, "
                    f"sentry_key={parsed.username}"
                ),
            },
        )
        return 200 <= resp.status_code < 300


def executar_com_guarda_sentry[T](
    funcao: Callable[[], T],
    dsn: str | None,
    servico: str,
    contexto: str,
) -> T:
    """Executa um pipeline reportando exceções não tratadas ao Sentry (`fatal`) antes de propagar.

    Ignora `SystemExit` e `KeyboardInterrupt` (subclasses diretas de `BaseException`) para que
    saídas controladas via `sys.exit(1)` após erros já relatados não gerem alarmes `fatal` falsos.
    """
    try:
        return funcao()
    except Exception as exc:
        relatar_erro_sentry(dsn, servico, contexto, exc, nivel="fatal")
        raise
