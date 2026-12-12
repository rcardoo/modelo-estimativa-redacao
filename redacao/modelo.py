"""Qwen3-1.7B quantizado em 4 bits com adaptadores LoRA e uma camada de regressão para as 5 competências."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

import redacao  # noqa: F401
from redacao.config import COMPETENCIAS, NOTA_MAXIMA

MODELO_BASE = "Qwen/Qwen3-1.7B"
CAMADAS_LORA = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass(frozen=True)
class ConfigLora:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05


def _quantizacao() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def carregar_tokenizador():
    return AutoTokenizer.from_pretrained(MODELO_BASE)


def _modelo_base(tokenizador):
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO_BASE,
        num_labels=len(COMPETENCIAS),
        problem_type="regression",
        quantization_config=_quantizacao(),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    modelo.config.pad_token_id = tokenizador.pad_token_id
    return modelo


def novo_modelo(tokenizador, config: ConfigLora = ConfigLora()):
    """Modelo pronto para treino: base congelada em 4 bits e adaptadores LoRA treináveis."""
    modelo = _modelo_base(tokenizador)
    modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    modelo.enable_input_require_grads()
    lora = LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=CAMADAS_LORA,
        task_type="SEQ_CLS",
    )
    return get_peft_model(modelo, lora)


def carregar_modelo_treinado(pasta: Path, tokenizador):
    modelo = PeftModel.from_pretrained(_modelo_base(tokenizador), pasta)
    modelo.eval()
    return modelo


@torch.no_grad()
def prever(modelo, tokenizador, textos: list[str]) -> pd.DataFrame:
    """Nota prevista de cada competência, na escala de 0 a 200, antes do arredondamento."""
    modelo.eval()
    linhas = []
    for texto in textos:
        entrada = tokenizador(texto, return_tensors="pt").to(modelo.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            saida = modelo(**entrada).logits.float().squeeze(0).cpu().numpy()
        linhas.append(np.clip(saida, 0, 1) * NOTA_MAXIMA)
    return pd.DataFrame(linhas, columns=COMPETENCIAS)
