import pandas as pd

from redacao.entrada import entradas, montar_entrada


def test_entrada_tem_o_tema_antes_da_redacao():
    entrada = montar_entrada("  Porte de armas  ", "Primeiro parágrafo.\nSegundo parágrafo.\n")
    assert entrada == "Tema: Porte de armas\n\nRedação:\nPrimeiro parágrafo.\nSegundo parágrafo."


def test_entradas_monta_uma_por_redacao():
    redacoes = pd.DataFrame({"titulo_tema": ["A", "B"], "texto": ["texto a", "texto b"]})
    assert entradas(redacoes) == ["Tema: A\n\nRedação:\ntexto a", "Tema: B\n\nRedação:\ntexto b"]
