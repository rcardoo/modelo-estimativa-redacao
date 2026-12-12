import pandas as pd
import pytest

from redacao.dados import limpar, remover_correcoes_embutidas, separar_por_tema


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("os escravos pintava pintavam os rostos", "os escravos pintava os rostos"),
        ("os dias do brasil Brasil estão contados", "os dias do brasil estão contados"),
        ("Em primeiro lugar lugar, com 726 mil presos", "Em primeiro lugar, com 726 mil presos"),
        ("a casa e o carro", "a casa e o carro"),
        ("o tema temático da prova", "o tema temático da prova"),
    ],
)
def test_remove_so_a_correcao_e_mantem_a_palavra_do_aluno(texto, esperado):
    assert remover_correcoes_embutidas(texto) == esperado


def _bruto(textos, temas=None):
    n = len(textos)
    return pd.DataFrame(
        {
            "prompt": temas or list(range(n)),
            "essay": [str(paragrafos) for paragrafos in textos],
            **{c: [120] * n for c in ["c1", "c2", "c3", "c4", "c5"]},
        }
    )


def test_limpar_remove_vazias_e_duplicadas_e_junta_paragrafos():
    bruto = _bruto([["Primeiro parágrafo.", "Segundo parágrafo."], [], ["Primeiro parágrafo.", "Segundo parágrafo."]])
    redacoes = limpar(bruto)
    assert len(redacoes) == 1
    assert redacoes.texto.iloc[0] == "Primeiro parágrafo.\nSegundo parágrafo."
    assert redacoes.nota.iloc[0] == 600


def test_limpar_mantem_redacoes_curtas():
    redacoes = limpar(_bruto([["Texto muito curto."]]))
    assert len(redacoes) == 1


def test_separacao_por_tema_nao_mistura_temas():
    redacoes = pd.DataFrame({"tema": [t for t in range(40) for _ in range(5)]})
    divisao = separar_por_tema(redacoes)
    assert set(divisao) == {"treino", "validacao", "teste"}
    assert (redacoes.assign(divisao=divisao).groupby("tema").divisao.nunique() == 1).all()


def test_separacao_por_tema_e_reprodutivel():
    redacoes = pd.DataFrame({"tema": list(range(30))})
    assert separar_por_tema(redacoes).equals(separar_por_tema(redacoes))
