# SPDX-FileCopyrightText: Copyright (C) 2026 Aresta Climb Contributors
# SPDX-License-Identifier: MPL-2.0

"""Testes comportamentais do guardião CI dos modelos ONNX versionados em `modelos/`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper

from aresta_pipelines.modelos_onnx.nucleo_mlp_onnx import ConstrutorGrafoOnnx
from tests.validador_modelos_onnx import (
    CONTRATOS_MODELOS_VERSIONADOS,
    auditar_invariantes_saida,
    validar_higiene_arquivos_modelos,
    validar_modelos_onnx_repositorio,
)


def _criar_onnx_minimo(
    caminho: Path,
    *,
    d_in: int,
    d_out: int,
    nome_saida: str,
    bias_saida: list[float] | None = None,
) -> str:
    """Cria um artefato ONNX `opset 17` mínimo com nó `IsNaN` para testes comportamentais reais."""
    g = ConstrutorGrafoOnnx()
    c_zero = g.adicionar_constante("z0", np.zeros((1, d_in), dtype=np.float32))
    c_w = g.adicionar_constante("w0", np.zeros((d_in, d_out), dtype=np.float32))
    b_vals = np.array(bias_saida if bias_saida is not None else [0.2] * d_out, dtype=np.float32)
    c_b = g.adicionar_constante("b0", b_vals)
    g.nos.append(helper.make_node("IsNaN", ["features"], ["m_nan"]))
    g.nos.append(helper.make_node("Where", ["m_nan", c_zero, "features"], ["x_limpo"]))
    g.nos.append(helper.make_node("MatMul", ["x_limpo", c_w], ["mm"]))
    g.nos.append(helper.make_node("Add", ["mm", c_b], [nome_saida]))
    entrada_info = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", d_in])
    saida_info = helper.make_tensor_value_info(nome_saida, TensorProto.FLOAT, ["batch", d_out])
    g.finalizar_e_salvar("teste_minimo", entrada_info, saida_info, caminho)
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def test_auditar_invariantes_saida_detecta_violacoes_reais_por_familia():
    assert auditar_invariantes_saida("chuva_4cabecas", np.array([[1.5, 0.8, 0.5, 0.2]], dtype=np.float32)) == []
    erros_chuva = auditar_invariantes_saida("chuva_4cabecas", np.array([[-0.1, 0.3, 0.6, 0.9]], dtype=np.float32))
    assert any("chuva" in e for e in erros_chuva)
    assert any("monotonicidade" in e for e in erros_chuva)

    erros_nan = auditar_invariantes_saida("chuva_4cabecas", np.array([[np.nan, 0.5, 0.3, 0.1]], dtype=np.float32))
    assert any("não finitos" in e for e in erros_nan)

    toa = np.array([500.0], dtype=np.float32)
    assert auditar_invariantes_saida("secagem_4vars", np.array([[22.0, 18.0, 3.0, 250.0]], dtype=np.float32), toa) == []
    erros_sec = auditar_invariantes_saida("secagem_4vars", np.array([[15.0, 19.0, -1.0, 620.0]], dtype=np.float32), toa)
    assert any("Td > T" in e for e in erros_sec)
    assert any("vento" in e for e in erros_sec)
    assert any("radiação" in e for e in erros_sec)

    assert auditar_invariantes_saida("raios_3alvos", np.array([[0.6, 0.4, 0.3]], dtype=np.float32)) == []
    erros_raios = auditar_invariantes_saida("raios_3alvos", np.array([[0.3, 0.5, 0.6]], dtype=np.float32))
    assert any("inclusão" in e for e in erros_raios)


def test_validador_detecta_catalogo_ausente_hash_divergente_drift_e_caminho_local(tmp_path: Path):
    assert any("ausente" in e for e in validar_modelos_onnx_repositorio(tmp_path))

    # Montar repositório sintético com falhas deliberadas (hash divergente, drift de doc, caminho local, contrato ausente)
    pasta_mod = tmp_path / "modelos"
    pasta_fam = pasta_mod / "golden_set_v2"
    pasta_fam.mkdir(parents=True)
    pasta_src = tmp_path / "src" / "aresta_pipelines" / "observacoes"
    pasta_src.mkdir(parents=True)
    pasta_onnx = tmp_path / "src" / "aresta_pipelines" / "modelos_onnx"
    pasta_onnx.mkdir(parents=True)

    arq_onnx = pasta_fam / "combinado_areal_v2_mlp_onnx.onnx"
    _criar_onnx_minimo(
        arq_onnx,
        d_in=18,
        d_out=4,
        nome_saida="previsoes_4cabecas",
        bias_saida=[-0.5, 0.2, 0.5, 0.8],
    )

    (pasta_src / "mlp_residual_onnx_v2.md").write_text("# Canonica\n", encoding="utf-8")
    (pasta_fam / "mlp_residual_onnx_v2.md").write_text("# Desatualizada\n", encoding="utf-8")
    (pasta_onnx / "arquitetura_mlp_multihead_onnx.md").write_text("# Guia\n", encoding="utf-8")
    (pasta_fam / "arquitetura_mlp_multihead_onnx.md").write_text("# Guia\n", encoding="utf-8")
    (pasta_fam / "manifesto.json").write_text(
        json.dumps({"caminho": r"C:\Users\dev\scratch\modelo.onnx"}), encoding="utf-8"
    )

    catalogo = {
        "guia_arquitetura": "src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md",
        "modelos": [
            {
                "id": "combinado_areal_v2_mlp_onnx",
                "familia": "golden_set_v2",
                "caminho_onnx": "modelos/golden_set_v2/combinado_areal_v2_mlp_onnx.onnx",
                "sha256": "0" * 64,
                "tamanho_bytes": 1,
                "opset_version": 17,
                "input_name": "features",
                "n_features": 18,
                "output_name": "previsoes_4cabecas",
                "n_saidas": 4,
                "manifesto": "modelos/golden_set_v2/manifesto.json",
                "ficha_tecnica_canonica": "src/aresta_pipelines/observacoes/mlp_residual_onnx_v2.md",
                "ficha_tecnica_copia": "modelos/golden_set_v2/mlp_residual_onnx_v2.md",
                "guia_arquitetura_copia": "modelos/golden_set_v2/arquitetura_mlp_multihead_onnx.md",
            },
            {
                "id": "modelo_fantasma_sem_contrato",
            },
        ],
    }
    (pasta_mod / "catalogo_modelos.json").write_text(json.dumps(catalogo), encoding="utf-8")

    erros = validar_modelos_onnx_repositorio(tmp_path)
    assert any("SHA-256" in e for e in erros)
    assert any("tamanho" in e for e in erros)
    assert any("divergente" in e for e in erros)
    assert any("obrigatórios ausentes" in e for e in erros)
    assert any("desconhecido" in e for e in erros)
    assert any("chuva negativa" in e for e in erros)
    assert any("caminho local" in e for e in validar_higiene_arquivos_modelos(pasta_mod))


def test_validador_detecta_arquivo_onnx_ausente_e_assinatura_invalida(tmp_path: Path):
    pasta_mod = tmp_path / "modelos"
    pasta_fam = pasta_mod / "previsao_raios_v2"
    pasta_fam.mkdir(parents=True)
    pasta_onnx = tmp_path / "src" / "aresta_pipelines" / "modelos_onnx"
    pasta_onnx.mkdir(parents=True)
    (pasta_onnx / "arquitetura_mlp_multihead_onnx.md").write_text("# Guia\n", encoding="utf-8")

    arq_errado = pasta_fam / "mlp_raios_multihead_7d_v2.onnx"
    sha_errado = _criar_onnx_minimo(arq_errado, d_in=10, d_out=2, nome_saida="saida_errada")

    catalogo = {
        "guia_arquitetura": "src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md",
        "modelos": [
            {
                "id": "combinado_areal_v2_mlp_onnx",
                "caminho_onnx": "modelos/golden_set_v2/inexistente.onnx",
                "sha256": "a" * 64,
                "tamanho_bytes": 10,
                "opset_version": 17,
                "input_name": "features",
                "n_features": 18,
                "output_name": "previsoes_4cabecas",
                "n_saidas": 4,
                "manifesto": "modelos/golden_set_v2/nao_existe.json",
                "ficha_tecnica_canonica": "src/aresta_pipelines/observacoes/nao_existe.md",
                "ficha_tecnica_copia": "modelos/golden_set_v2/nao_existe.md",
                "guia_arquitetura_copia": "modelos/golden_set_v2/arquitetura_mlp_multihead_onnx.md",
            },
            {
                "id": "mlp_raios_multihead_7d_v2",
                "caminho_onnx": "modelos/previsao_raios_v2/mlp_raios_multihead_7d_v2.onnx",
                "sha256": sha_errado,
                "tamanho_bytes": arq_errado.stat().st_size,
                "opset_version": 17,
                "input_name": "features",
                "n_features": 96,
                "output_name": "probs_3alvos",
                "n_saidas": 3,
                "manifesto": "modelos/previsao_raios_v2/nao_existe.json",
                "ficha_tecnica_canonica": "src/aresta_pipelines/modelos_onnx/arquitetura_mlp_multihead_onnx.md",
                "ficha_tecnica_copia": "modelos/previsao_raios_v2/nao_existe.md",
                "guia_arquitetura_copia": "modelos/previsao_raios_v2/nao_existe.md",
            },
        ],
    }
    (pasta_mod / "catalogo_modelos.json").write_text(json.dumps(catalogo), encoding="utf-8")

    erros = validar_modelos_onnx_repositorio(tmp_path)
    assert any("ONNX ausente" in e for e in erros)
    assert any("contrato de tensor" in e for e in erros)
    assert any("manifesto ausente" in e for e in erros)


def test_todos_os_5_modelos_onnx_versionados_no_repositorio_sao_integros_em_cpu():
    raiz = Path(__file__).resolve().parents[1]
    assert len(CONTRATOS_MODELOS_VERSIONADOS) == 5
    erros = validar_modelos_onnx_repositorio(raiz)
    assert erros == [], "Modelos ONNX versionados falharam na auditoria CI:\n" + "\n".join(erros)
