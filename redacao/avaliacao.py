"""Métricas de avaliação das notas previstas."""

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from redacao.config import COMPETENCIAS, NOTA_MAXIMA, NOTAS_POSSIVEIS


def arredondar_nota(valores: np.ndarray) -> np.ndarray:
    """Leva cada valor para a nota válida mais próxima (0, 40, ..., 200)."""
    passo = NOTAS_POSSIVEIS[1] - NOTAS_POSSIVEIS[0]
    return np.clip(np.rint(np.asarray(valores, dtype=float) / passo) * passo, 0, NOTA_MAXIMA).astype(int)


def avaliar(reais: pd.DataFrame, previstas: pd.DataFrame) -> pd.DataFrame:
    """Métricas por competência e para a nota total.

    erro_medio: diferença média, em pontos, entre a nota prevista e a real
    acerto_exato: fração de notas previstas exatamente iguais às reais
    acerto_vizinho: fração de notas que erram por no máximo 40 pontos
    qwk: kappa quadrático ponderado, a concordância usada em correção automática de redações (1 = perfeita)
    """
    linhas = []
    for competencia in COMPETENCIAS:
        real = reais[competencia].to_numpy()
        prevista = arredondar_nota(previstas[competencia].to_numpy())
        linhas.append(
            {
                "competencia": competencia,
                "erro_medio": float(np.abs(prevista - real).mean()),
                "acerto_exato": float((prevista == real).mean()),
                "acerto_vizinho": float((np.abs(prevista - real) <= 40).mean()),
                "qwk": float(cohen_kappa_score(real, prevista, weights="quadratic", labels=NOTAS_POSSIVEIS)),
            }
        )
    total_real = reais[COMPETENCIAS].sum(axis=1).to_numpy()
    total_previsto = sum(arredondar_nota(previstas[c].to_numpy()) for c in COMPETENCIAS)
    linhas.append(
        {
            "competencia": "total",
            "erro_medio": float(np.abs(total_previsto - total_real).mean()),
            "acerto_exato": float((total_previsto == total_real).mean()),
            "acerto_vizinho": float((np.abs(total_previsto - total_real) <= 40).mean()),
            "qwk": float(
                cohen_kappa_score(total_real // 40, total_previsto // 40, weights="quadratic", labels=list(range(26)))
            ),
        }
    )
    return pd.DataFrame(linhas).set_index("competencia")


def referencia_media(treino: pd.DataFrame, alvo: pd.DataFrame) -> pd.DataFrame:
    """Previsão de referência: a nota média do treino em cada competência, para todas as redações."""
    medias = treino[COMPETENCIAS].mean()
    return pd.DataFrame({c: np.full(len(alvo), medias[c]) for c in COMPETENCIAS}, index=alvo.index)
