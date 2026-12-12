"""Baixa o corpus Essay-BR estendido, limpa as redações e separa treino, validação e teste por tema.

Uso:
    python -m redacao.dados

Fonte:
    Essay-BR estendido (Marinho, Anchiêta e Moura, 2022), github.com/lplnufpi/essay-br, licença MIT
"""

import ast
import re
import urllib.request

import numpy as np
import pandas as pd

from redacao.config import (
    ARQUIVO_REDACOES,
    COMPETENCIAS,
    FRACAO_TREINO,
    FRACAO_VALIDACAO,
    PASTA_BRUTOS,
    SEMENTE,
)

URL_BASE = "https://raw.githubusercontent.com/lplnufpi/essay-br/main/extended-corpus/"
ARQUIVOS_FONTE = ["extended_essay-br.csv", "prompts.csv"]
CORRECAO_EMBUTIDA = re.compile(r"\b(\w{3,})\s+\1\w{0,3}\b", re.IGNORECASE)


def baixar_corpus() -> None:
    PASTA_BRUTOS.mkdir(parents=True, exist_ok=True)
    for nome in ARQUIVOS_FONTE:
        destino = PASTA_BRUTOS / nome
        if destino.exists():
            continue
        print(f"Baixando {nome}...")
        requisicao = urllib.request.Request(URL_BASE + nome, headers={"User-Agent": "modelo-estimativa-redacao"})
        with urllib.request.urlopen(requisicao, timeout=60) as resposta:
            destino.write_bytes(resposta.read())


def remover_correcoes_embutidas(texto: str) -> str:
    """Mantém a forma escrita pelo aluno e remove a correção que o site de origem colou logo depois.

    Exemplos: "pintava pintavam" vira "pintava"; "brasil Brasil" vira "brasil".
    """
    return CORRECAO_EMBUTIDA.sub(r"\1", texto)


def limpar(bruto: pd.DataFrame, titulos: dict[int, str] | None = None) -> pd.DataFrame:
    """Junta os parágrafos, desfaz as correções embutidas, remove redações vazias e duplicadas."""
    titulos = titulos or {}
    redacoes = pd.DataFrame(
        {
            "tema": bruto.prompt.astype(int),
            "titulo_tema": bruto.prompt.astype(int).map(titulos).astype("object").fillna("").astype(str).str.strip(),
            "texto": bruto.essay.apply(ast.literal_eval).apply("\n".join).apply(remover_correcoes_embutidas),
            **{competencia: bruto[competencia].astype(int) for competencia in COMPETENCIAS},
        }
    )
    redacoes["texto"] = redacoes.texto.str.strip()
    redacoes = redacoes[redacoes.texto.str.split().str.len() > 0]
    redacoes = redacoes.drop_duplicates("texto").reset_index(drop=True)
    redacoes["nota"] = redacoes[COMPETENCIAS].sum(axis=1)
    return redacoes


def separar_por_tema(redacoes: pd.DataFrame, semente: int = SEMENTE) -> pd.Series:
    """Sorteia os temas (não as redações) entre treino, validação e teste."""
    temas = np.random.default_rng(semente).permutation(redacoes.tema.unique())
    corte_treino = int(len(temas) * FRACAO_TREINO)
    corte_validacao = int(len(temas) * (FRACAO_TREINO + FRACAO_VALIDACAO))
    divisao = {tema: "treino" for tema in temas[:corte_treino]}
    divisao |= {tema: "validacao" for tema in temas[corte_treino:corte_validacao]}
    divisao |= {tema: "teste" for tema in temas[corte_validacao:]}
    return redacoes.tema.map(divisao)


def main() -> None:
    baixar_corpus()
    bruto = pd.read_csv(PASTA_BRUTOS / "extended_essay-br.csv")
    temas = pd.read_csv(PASTA_BRUTOS / "prompts.csv")
    redacoes = limpar(bruto, dict(zip(temas.id.astype(int), temas.title.astype(str), strict=True)))
    redacoes["divisao"] = separar_por_tema(redacoes)
    redacoes.insert(0, "id", range(len(redacoes)))
    redacoes.to_csv(ARQUIVO_REDACOES, index=False)

    print(f"{len(bruto)} redações no corpus, {len(redacoes)} após a limpeza")
    resumo = redacoes.groupby("divisao").agg(
        redacoes=("id", "size"), temas=("tema", "nunique"), nota_media=("nota", "mean")
    )
    print(resumo.loc[["treino", "validacao", "teste"]].round(0).to_string())


if __name__ == "__main__":
    main()
