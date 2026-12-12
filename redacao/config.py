"""Caminhos e constantes compartilhadas pelo projeto."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "data"
PASTA_BRUTOS = PASTA_DADOS / "bruto"
PASTA_MODELOS = RAIZ / "modelos"

ARQUIVO_REDACOES = PASTA_DADOS / "redacoes.csv"
ARQUIVO_RESULTADOS = PASTA_DADOS / "resultados.csv"

COMPETENCIAS = ["c1", "c2", "c3", "c4", "c5"]
NOMES_COMPETENCIAS = {
    "c1": "Domínio da norma culta",
    "c2": "Compreensão do tema e do gênero",
    "c3": "Seleção e organização das informações",
    "c4": "Coesão textual",
    "c5": "Proposta de intervenção",
}
NOTAS_POSSIVEIS = [0, 40, 80, 120, 160, 200]
NOTA_MAXIMA = 200

SEMENTE = 42
FRACAO_TREINO = 0.70
FRACAO_VALIDACAO = 0.15

AUTOR = "rcardoo"
URL_AUTOR = "https://github.com/rcardoo"
PASTA_MODELO_TREINADO = PASTA_MODELOS / "mmbert-small"
NOME_MODELO = "mmbert_small"
