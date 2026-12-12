"""Converte o modelo treinado para ONNX, no formato que o Transformers.js usa para rodar no navegador.

Uso:
    python -m redacao.exportar

Gera em modelos/mmbert-small-onnx/:
    onnx/model.onnx             precisão completa (~560 MB)
    onnx/model_quantized.onnx   vocabulário em 8 bits e o restante em precisão completa (~270 MB), sem perda de nota
    config.json, tokenizer.json, tokenizer_config.json
"""

import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import redacao  # noqa: F401
from redacao.config import PASTA_MODELO_TREINADO, PASTA_MODELOS
from redacao.entrada import montar_entrada

PASTA_ONNX = PASTA_MODELOS / "mmbert-small-onnx"
ARQUIVOS_COPIADOS = ["config.json", "tokenizer.json", "tokenizer_config.json"]


def exportar_onnx(origem: Path, destino: Path) -> Path:
    modelo = AutoModelForSequenceClassification.from_pretrained(origem, attn_implementation="eager").eval()
    tokenizador = AutoTokenizer.from_pretrained(origem)
    exemplo = tokenizador(montar_entrada("Tema de exemplo", "Texto de exemplo."), return_tensors="pt")
    arquivo = destino / "onnx" / "model.onnx"
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    eixos = {0: "lote", 1: "tokens"}
    torch.onnx.export(
        modelo,
        (exemplo["input_ids"], exemplo["attention_mask"]),
        arquivo,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": eixos, "attention_mask": eixos, "logits": {0: "lote"}},
        opset_version=17,
        dynamo=False,
    )
    for nome in ARQUIVOS_COPIADOS:
        shutil.copy(origem / nome, destino / nome)
    return arquivo


def comprimir_vocabulario(arquivo: Path) -> Path:
    """Guarda só a tabela de vocabulário em 8 bits.

    O vocabulário é a maior parte do modelo e aceita a compressão sem mudar as notas. As camadas internas
    (multiplicações de matrizes) ficam em precisão completa, porque comprimi-las distorce as previsões.
    """
    comprimido = arquivo.with_name("model_quantized.onnx")
    quantize_dynamic(arquivo, comprimido, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    return comprimido


def main() -> None:
    arquivo = exportar_onnx(PASTA_MODELO_TREINADO, PASTA_ONNX)
    comprimido = comprimir_vocabulario(arquivo)
    for caminho in (arquivo, comprimido):
        print(f"{caminho.relative_to(PASTA_MODELOS.parent)}: {caminho.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
