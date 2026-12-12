import numpy as np
import pandas as pd
import pytest

from redacao.avaliacao import arredondar_nota, avaliar, referencia_media
from redacao.config import COMPETENCIAS


def test_arredondar_leva_para_multiplo_de_40_dentro_da_escala():
    valores = np.array([-15, 0, 19, 21, 143, 199, 230])
    assert arredondar_nota(valores).tolist() == [0, 0, 0, 40, 160, 200, 200]


def _notas(linhas):
    return pd.DataFrame(linhas, columns=COMPETENCIAS)


def test_previsao_perfeita_tem_erro_zero_e_qwk_um():
    reais = _notas([[0, 40, 80, 120, 160], [200, 160, 120, 80, 40], [120, 120, 120, 120, 120]])
    metricas = avaliar(reais, reais.astype(float))
    assert (metricas.erro_medio == 0).all()
    assert (metricas.acerto_exato == 1).all()
    assert metricas.qwk.to_numpy() == pytest.approx(1.0)


def test_erro_de_uma_faixa_conta_como_vizinho():
    reais = _notas([[120] * 5, [160] * 5])
    previstas = _notas([[160] * 5, [120] * 5]).astype(float)
    metricas = avaliar(reais, previstas)
    assert metricas.loc["c1", "erro_medio"] == 40
    assert metricas.loc["c1", "acerto_exato"] == 0
    assert metricas.loc["c1", "acerto_vizinho"] == 1
    assert metricas.loc["total", "erro_medio"] == 200


def test_referencia_media_repete_a_media_do_treino():
    treino = _notas([[100] * 5, [200] * 5])
    alvo = _notas([[0] * 5] * 3)
    previstas = referencia_media(treino, alvo)
    assert previstas.shape == (3, 5)
    assert (previstas == 150).all().all()
