# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do coletor contínuo de produção WeatherNext 3 (GCS Zarr v3)."""

from __future__ import annotations

import asyncio
import http.server
import io
import json
import threading
from datetime import UTC, datetime
from urllib.parse import parse_qs

import numpy as np
import polars as pl
import pytest
import zstandard as zstd
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from aresta_pipelines.coletores.weathernext3_gcs import (
    INNER_X,
    INNER_Y,
    NX_INNER,
    SHARD_T,
    SHARD_X,
    SHARD_Y,
    indice_init_para_utc,
)
from aresta_pipelines.fakes.cliente_r2_fake import ClienteR2Fake
from aresta_pipelines.fakes.servidor_http_fake import (
    ServidorHttpFake,
    gerar_shard_weathernext_zarr,
)
from aresta_pipelines.producao.coletor_weathernext3_producao import (
    coletar_weathernext3_producao,
    criar_provedor_token_service_account,
    deduplicar_celulas_weathernext_0p1,
    eh_ponto_em_pais_restrito,
)
from aresta_pipelines.producao.pontos_producao import PontoProducao


class _ServidorOAuth2Local:
    """Servidor HTTP local mínimo para validar troca JWT RS256 -> access_token via google-auth."""

    def __init__(self, resposta: dict[str, object], status: int = 200) -> None:
        self._resposta = resposta
        self._status = status
        self.requisicoes: list[dict[str, list[str]]] = []
        self._srv: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url_token(self) -> str:
        assert self._srv is not None
        host, porta = self._srv.server_address[:2]
        return f"http://{host}:{porta}/token"

    def __enter__(self) -> _ServidorOAuth2Local:
        pai = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                tam = int(self.headers.get("Content-Length", "0"))
                corpo = self.rfile.read(tam).decode("utf-8")
                pai.requisicoes.append(parse_qs(corpo))
                payload = json.dumps(pai._resposta).encode("utf-8")
                self.send_response(pai._status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()


def _gerar_sa_json(token_uri: str) -> str:
    chave = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = chave.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    return json.dumps(
        {
            "type": "service_account",
            "project_id": "aresta-teste",
            "private_key_id": "kid-1",
            "private_key": pem,
            "client_email": "aresta-clima@aresta-teste.iam.gserviceaccount.com",
            "client_id": "123456789",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": token_uri,
        }
    )


def test_filtro_paises_restritos_e_deduplicacao_weathernext_0p1():
    # Países restritos (Seção 1(c) dos termos do Google DeepMind WeatherNext)
    assert eh_ponto_em_pais_restrito(35.68, 139.76) is True  # Japão
    assert eh_ponto_em_pais_restrito(37.56, 126.97) is True  # Coreia do Sul
    assert eh_ponto_em_pais_restrito(-6.20, 106.84) is True  # Indonésia
    assert eh_ponto_em_pais_restrito(23.11, -82.36) is True  # Cuba
    assert eh_ponto_em_pais_restrito(35.68, 51.38) is True  # Irã
    assert eh_ponto_em_pais_restrito(45.00, 35.00) is True  # Crimeia
    # Brasil e demais regiões permitidas
    assert eh_ponto_em_pais_restrito(-19.30, -43.60) is False
    assert eh_ponto_em_pais_restrito(-22.95, -43.21) is False

    pub = [
        PontoProducao("publico", -19.31, -43.61),  # g0.1:-19.300,-43.600
        PontoProducao("publico", -19.32, -43.59),  # mesma célula!
        PontoProducao("publico", 35.68, 139.76),  # Japão -> bloqueado
    ]
    cal = [
        PontoProducao("calibracao", -19.29, -43.62),  # colide com público -> descartado da calibração
        PontoProducao("calibracao", -22.95, -43.21),  # calibração exclusiva
        PontoProducao("calibracao", 23.11, -82.36),  # Cuba -> bloqueado
    ]
    cels_pub, cels_cal = deduplicar_celulas_weathernext_0p1(pub, cal)
    assert len(cels_pub) == 1
    assert cels_pub[0].celula_id == "g0.1:-19.300,-43.600"
    assert cels_pub[0].escopo == "publico"
    assert len(cels_cal) == 1
    assert cels_cal[0].celula_id == "g0.1:-23.000,-43.200"
    assert cels_cal[0].escopo == "calibracao"


def test_criar_provedor_token_service_account_assina_jwt_e_falha_rapido_em_json_invalido():
    with pytest.raises(ValueError, match="GCP_WEATHERNEXT_SA_JSON"):
        criar_provedor_token_service_account("   ")
    with pytest.raises(ValueError, match="JSON inválido"):
        criar_provedor_token_service_account("{invalido")

    with _ServidorOAuth2Local({"access_token": "ya29.token_real_teste", "expires_in": 3600}) as srv_ok:
        provedor = criar_provedor_token_service_account(_gerar_sa_json(srv_ok.url_token))
        assert provedor() == "ya29.token_real_teste"
        # Segunda chamada reutiliza o token válido em cache sem nova requisição HTTP
        assert provedor() == "ya29.token_real_teste"
        assert len(srv_ok.requisicoes) == 1
        assert srv_ok.requisicoes[0]["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"]

    with _ServidorOAuth2Local({"access_token": "", "expires_in": 3600}) as srv_vazio:
        provedor_vazio = criar_provedor_token_service_account(_gerar_sa_json(srv_vazio.url_token))
        with pytest.raises(RuntimeError, match="token OAuth2"):
            provedor_vazio()


def test_coletar_weathernext3_producao_captura_fora_de_ordem_separa_escopos_e_poda_historico():
    srv = ServidorHttpFake()
    r2 = ClienteR2Fake()
    agora = datetime(2027, 1, 1, 14, 7, tzinfo=UTC)

    dt_00 = datetime(2027, 1, 1, 0, 0, tzinfo=UTC)
    dt_02 = datetime(2027, 1, 1, 2, 0, tzinfo=UTC)
    dt_06 = datetime(2027, 1, 1, 6, 0, tzinfo=UTC)
    dt_07 = datetime(2027, 1, 1, 7, 0, tzinfo=UTC)
    idx_00 = indice_init_para_utc(dt_00)
    idx_02 = indice_init_para_utc(dt_02)
    idx_06 = indice_init_para_utc(dt_06)
    idx_07 = indice_init_para_utc(dt_07)
    total_slots = idx_07 + 10

    proc = np.zeros(total_slots, dtype=bool)
    ml = np.zeros(total_slots, dtype="<i8")
    # 00Z pronta (168h+), 02Z parcial (< 12h), 06Z ainda pendente, 07Z pronta (12h+)
    proc[idx_00] = True
    ml[idx_00] = 360
    proc[idx_02] = True
    ml[idx_02] = 6  # abaixo do horizonte intermediário de teste (12h) -> ignorada!
    proc[idx_07] = True
    ml[idx_07] = 48

    def _atualizar_controle() -> None:
        srv.registrar("/stats/is_processed/c/0", zstd.ZstdCompressor().compress(proc.tobytes()))
        srv.registrar("/stats/max_lead_hours/c/0", zstd.ZstdCompressor().compress(ml.tobytes()))

    _atualizar_controle()

    pub = [PontoProducao("publico", -20.0, -44.0)]
    cal = [PontoProducao("calibracao", -23.0, -43.0)]
    cels_pub, cels_cal = deduplicar_celulas_weathernext_0p1(pub, cal)
    todas = [*cels_pub, *cels_cal]

    vars_teste = (
        "temperature_2m_mean",
        "total_precipitation_1hr_mean",
        "wind_speed_10m_mean",
        "u_component_of_wind_10m_mean",
        "v_component_of_wind_10m_mean",
    )
    valores = {
        "temperature_2m_mean": 297.15,  # 24.0 C
        "total_precipitation_1hr_mean": 0.0015,  # 1.5 mm
        "wind_speed_10m_mean": 5.0,  # 18.0 km/h
        "u_component_of_wind_10m_mean": 0.0,
        "v_component_of_wind_10m_mean": -4.0,  # 0°
    }

    def _registrar_rodada_shards(idx_run: int, n_t_blocos: int) -> None:
        por_shard: dict[tuple[int, int], set[int]] = {}
        for c in todas:
            sy, sx = c.idx_y // SHARD_Y, c.idx_x // SHARD_X
            ic_idx = ((c.idx_y % SHARD_Y) // INNER_Y) * NX_INNER + ((c.idx_x % SHARD_X) // INNER_X)
            por_shard.setdefault((sy, sx), set()).add(ic_idx)
        for var in vars_teste:
            for t_b in range(n_t_blocos):
                for (sy, sx), ics in por_shard.items():
                    blocos = {
                        ic: np.full((SHARD_T, INNER_Y, INNER_X), valores[var], dtype=np.float32)
                        for ic in ics
                    }
                    srv.registrar(
                        f"/stats/{var}/c/{idx_run}/{t_b}/{sy}/{sx}",
                        gerar_shard_weathernext_zarr(blocos),
                    )

    _registrar_rodada_shards(idx_00, 2)
    _registrar_rodada_shards(idx_07, 1)
    _registrar_rodada_shards(idx_06, 2)

    obj_00 = "weathernext_3_0_0_statistics/zarr/2026_to_present/20270101_00hr_01_preds/BQ_picked_grid_0p1deg"
    srv.registrar(
        f"/spatial/{obj_00}",
        json.dumps({"timeCreated": "2027-01-01T07:20:00Z"}).encode(),
        content_type="application/json",
    )

    with srv:
        # 1. Sem pontos elegíveis (apenas Japão) -> sem_pontos
        r_sem = asyncio.run(
            coletar_weathernext3_producao(
                rodadas_coletadas_ts=[],
                pontos_publicos=[PontoProducao("publico", 35.68, 139.76)],
                pontos_calibracao=[],
                cliente_r2=r2,
                provedor_token=lambda: "tok",
                url_stats_base=f"{srv.url_base}/stats",
                url_spatial_meta=f"{srv.url_base}/spatial",
                agora=agora,
                atraso_retry_s=0.0,
            )
        )
        assert r_sem["status"] == "sem_pontos"

        # 2. Tick 1 (com timestamp muito antigo na lista para exercitar poda > 36 h):
        #    coleta 00Z (60h) e 07Z (12h), sem travar por causa da 06Z pendente!
        ts_antigo = int(datetime(2026, 12, 29, 0, 0, tzinfo=UTC).timestamp())
        r1 = asyncio.run(
            coletar_weathernext3_producao(
                rodadas_coletadas_ts=[ts_antigo],
                pontos_publicos=pub,
                pontos_calibracao=cal,
                cliente_r2=r2,
                provedor_token=lambda: "tok",
                horizonte_principal_h=60,
                horizonte_intermediario_h=12,
                variaveis=vars_teste,
                url_stats_base=f"{srv.url_base}/stats",
                url_spatial_meta=f"{srv.url_base}/spatial",
                agora=agora,
                atraso_retry_s=0.0,
            )
        )
        assert r1["status"] == "ok"
        assert r1["rodadas_publicadas"] == ["2027-01-01T00:00:00Z", "2027-01-01T07:00:00Z"]
        assert r1["ultimo_init_ts"] == int(dt_07.timestamp())
        assert ts_antigo not in r1["rodadas_coletadas_ts"]  # type: ignore[operator]
        assert len(r1["chaves"]) == 4  # 2 rodadas x (publico + calibracao)

        chave_pub_00 = "v2/previsoes/weathernext_3/ano=2027/mes=01/dia=01/weathernext_3_20270101T000000Z.parquet"
        chave_cal_07 = "v2/calibracao/previsoes/weathernext_3/ano=2027/mes=01/dia=01/weathernext_3_20270101T070000Z.parquet"
        df_00 = pl.read_parquet(io.BytesIO(r2.baixar_objeto(chave_pub_00)))
        assert df_00.height == 60
        assert abs(float(df_00["temp_c"][0]) - 24.0) < 1e-3
        assert abs(float(df_00["chuva_mm"][0]) - 1.5) < 1e-3
        assert abs(float(df_00["vento_kmh"][0]) - 18.0) < 1e-3
        assert abs(float(df_00["vento_dir_graus"][0]) - 0.0) < 1e-2
        assert df_00["created_at_utc"][0] == datetime(2027, 1, 1, 7, 20, tzinfo=UTC)

        df_07 = pl.read_parquet(io.BytesIO(r2.baixar_objeto(chave_cal_07)))
        assert df_07.height == 12
        assert df_07["created_at_utc"][0] is None

        # 3. Tick 2 imediato: idempotente -> sem_rodada_nova
        r2_res = asyncio.run(
            coletar_weathernext3_producao(
                rodadas_coletadas_ts=list(r1["rodadas_coletadas_ts"]),  # type: ignore[arg-type]
                pontos_publicos=pub,
                pontos_calibracao=cal,
                cliente_r2=r2,
                provedor_token=lambda: "tok",
                horizonte_principal_h=60,
                horizonte_intermediario_h=12,
                variaveis=vars_teste,
                url_stats_base=f"{srv.url_base}/stats",
                url_spatial_meta=f"{srv.url_base}/spatial",
                agora=agora,
                atraso_retry_s=0.0,
            )
        )
        assert r2_res["status"] == "sem_rodada_nova"

        # 4. Tick 3: 06Z fica pronta atrasada -> é coletada mesmo com 07Z já gravada!
        proc[idx_06] = True
        ml[idx_06] = 360
        _atualizar_controle()
        r3 = asyncio.run(
            coletar_weathernext3_producao(
                rodadas_coletadas_ts=list(r1["rodadas_coletadas_ts"]),  # type: ignore[arg-type]
                pontos_publicos=pub,
                pontos_calibracao=[],  # exercita também escopo apenas público (sem calibração)
                cliente_r2=r2,
                provedor_token=lambda: "tok",
                horizonte_principal_h=60,
                horizonte_intermediario_h=12,
                variaveis=("temperature_2m_mean",),  # sem u/v -> exercita ausência de vento_dir_graus
                url_stats_base=f"{srv.url_base}/stats",
                url_spatial_meta=f"{srv.url_base}/spatial",
                agora=agora,
                max_rodadas_por_tick=1,
                atraso_retry_s=0.0,
            )
        )
        assert r3["status"] == "ok"
        assert r3["rodadas_publicadas"] == ["2027-01-01T06:00:00Z"]
        assert r3["ultimo_init_ts"] == int(dt_07.timestamp())
        assert int(dt_06.timestamp()) in r3["rodadas_coletadas_ts"]  # type: ignore[operator]
        assert len(r3["chaves"]) == 1
