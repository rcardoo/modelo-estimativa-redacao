"""Formato do texto que o modelo lê."""

import pandas as pd


def montar_entrada(titulo_tema: str, texto: str) -> str:
    """O tema proposto seguido da redação."""
    return f"Tema: {titulo_tema.strip()}\n\nRedação:\n{texto.strip()}"


def entradas(redacoes: pd.DataFrame) -> list[str]:
    return [montar_entrada(t, x) for t, x in zip(redacoes.titulo_tema, redacoes.texto, strict=True)]
