"""mmBERT-small com uma camada de regressão para as 5 competências, ajustado por inteiro (fine-tuning completo)."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import redacao  # noqa: F401
from redacao.config import COMPETENCIAS, NOTA_MAXIMA

MODELO_BASE = "jhu-clsp/mmBERT-small"


def dispositivo() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def carregar_tokenizador(origem: str | Path = MODELO_BASE):
    return AutoTokenizer.from_pretrained(origem)


def novo_modelo():
    """Modelo pré-treinado com uma camada nova de 5 saídas, pronto para o ajuste."""
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO_BASE, num_labels=len(COMPETENCIAS), problem_type="regression"
    )
    return modelo.to(dispositivo())


def carregar_modelo_treinado(pasta: Path):
    modelo = AutoModelForSequenceClassification.from_pretrained(pasta).to(dispositivo())
    modelo.eval()
    return modelo


@torch.no_grad()
def prever(modelo, tokenizador, textos: list[str]) -> pd.DataFrame:
    """Nota prevista de cada competência, na escala de 0 a 200, antes do arredondamento."""
    modelo.eval()
    linhas = []
    for texto in textos:
        entrada = tokenizador(texto, return_tensors="pt").to(modelo.device)
        with torch.autocast(modelo.device.type, dtype=torch.bfloat16, enabled=modelo.device.type == "cuda"):
            saida = modelo(**entrada).logits.float().squeeze(0).cpu().numpy()
        linhas.append(np.clip(saida, 0, 1) * NOTA_MAXIMA)
    return pd.DataFrame(linhas, columns=COMPETENCIAS)
