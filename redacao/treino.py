"""Ajusta o mmBERT-small para prever as notas das competências e avalia no conjunto de teste.

Uso:
    python -m redacao.treino                  treino completo
    python -m redacao.treino --limite 40      teste rápido com poucas redações
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

import redacao  # noqa: F401
from redacao.avaliacao import avaliar, referencia_media
from redacao.config import (
    ARQUIVO_REDACOES,
    ARQUIVO_RESULTADOS,
    COMPETENCIAS,
    NOME_MODELO,
    NOTA_MAXIMA,
    PASTA_MODELO_TREINADO,
    PASTA_MODELOS,
    SEMENTE,
)
from redacao.entrada import entradas
from redacao.modelo import carregar_modelo_treinado, carregar_tokenizador, novo_modelo, prever


@dataclass(frozen=True)
class ConfigTreino:
    epocas: int = 4
    taxa_aprendizado: float = 3e-5
    acumulacao: int = 8
    aquecimento: float = 0.05
    semente: int = SEMENTE


def _alvos(redacoes: pd.DataFrame) -> np.ndarray:
    return redacoes[COMPETENCIAS].to_numpy(dtype=np.float32) / NOTA_MAXIMA


def treinar(treino: pd.DataFrame, validacao: pd.DataFrame, config: ConfigTreino, destino) -> None:
    """Treina e salva o modelo da época com menor erro na validação."""
    torch.manual_seed(config.semente)
    rng = np.random.default_rng(config.semente)
    tokenizador = carregar_tokenizador()
    modelo = novo_modelo()
    parametros = [p for p in modelo.parameters() if p.requires_grad]
    otimizador = torch.optim.AdamW(parametros, lr=config.taxa_aprendizado, weight_decay=0.01)
    passos = config.epocas * int(np.ceil(len(treino) / config.acumulacao))
    aquecimento = max(1, int(passos * config.aquecimento))
    agenda = torch.optim.lr_scheduler.LambdaLR(
        otimizador,
        lambda p: min(1.0, (p + 1) / aquecimento) * max(0.0, (passos - p) / max(1, passos - aquecimento)),
    )

    textos, alvos = entradas(treino), _alvos(treino)
    textos_validacao = entradas(validacao)
    melhor_erro = float("inf")
    for epoca in range(1, config.epocas + 1):
        modelo.train()
        ordem = rng.permutation(len(textos))
        inicio, perda_acumulada = time.time(), 0.0
        for k, i in enumerate(ordem, start=1):
            entrada = tokenizador(textos[i], return_tensors="pt").to(modelo.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                saida = modelo(**entrada).logits.float().squeeze(0)
            perda = torch.nn.functional.mse_loss(saida, torch.from_numpy(alvos[i]).to(saida.device))
            (perda / config.acumulacao).backward()
            perda_acumulada += perda.item()
            if k % config.acumulacao == 0 or k == len(ordem):
                torch.nn.utils.clip_grad_norm_(parametros, 1.0)
                otimizador.step()
                agenda.step()
                otimizador.zero_grad()
            if k % 200 == 0 or k == len(ordem):
                minutos = (time.time() - inicio) / 60
                restante = minutos / k * (len(ordem) - k)
                print(
                    f"época {epoca} | {k}/{len(ordem)} | perda {perda_acumulada / k:.4f} | "
                    f"{minutos:.0f} min, faltam ~{restante:.0f} min",
                    flush=True,
                )

        previstas = prever(modelo, tokenizador, textos_validacao)
        erro = float(avaliar(validacao, previstas).loc["total", "erro_medio"])
        print(f"época {epoca} | erro médio da nota total na validação: {erro:.1f} pontos", flush=True)
        if erro < melhor_erro:
            melhor_erro = erro
            modelo.save_pretrained(destino)
            tokenizador.save_pretrained(destino)
            print(f"melhor modelo salvo em {destino}", flush=True)

    (destino / "treino.json").write_text(
        json.dumps({"treino": asdict(config), "melhor_erro_validacao": melhor_erro}), encoding="utf-8"
    )


def avaliar_no_teste(destino, treino: pd.DataFrame, teste: pd.DataFrame) -> pd.DataFrame:
    tokenizador = carregar_tokenizador(destino)
    modelo = carregar_modelo_treinado(destino)
    resultados = {
        "referencia_media": avaliar(teste, referencia_media(treino, teste)),
        NOME_MODELO: avaliar(teste, prever(modelo, tokenizador, entradas(teste))),
    }
    return pd.concat(resultados, names=["modelo"]).round(4).reset_index()


def salvar_resultados(tabela: pd.DataFrame) -> None:
    """Atualiza as linhas destes modelos e mantém as dos outros modelos já avaliados no mesmo teste."""
    if ARQUIVO_RESULTADOS.exists():
        anteriores = pd.read_csv(ARQUIVO_RESULTADOS)
        tabela = pd.concat([anteriores[~anteriores.modelo.isin(tabela.modelo)], tabela])
    tabela.to_csv(ARQUIVO_RESULTADOS, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limite", type=int, help="sorteia N redações de cada divisão (teste rápido)")
    parser.add_argument("--epocas", type=int, default=ConfigTreino.epocas)
    args = parser.parse_args()

    redacoes = pd.read_csv(ARQUIVO_REDACOES)
    divisoes = {nome: redacoes[redacoes.divisao == nome] for nome in ("treino", "validacao", "teste")}
    if args.limite:
        divisoes = {
            nome: tabela.sample(min(args.limite, len(tabela)), random_state=SEMENTE)
            for nome, tabela in divisoes.items()
        }
    destino = PASTA_MODELOS / "mmbert-small-teste" if args.limite else PASTA_MODELO_TREINADO
    destino.mkdir(parents=True, exist_ok=True)

    treinar(divisoes["treino"], divisoes["validacao"], ConfigTreino(epocas=args.epocas), destino)
    tabela = avaliar_no_teste(destino, divisoes["treino"], divisoes["teste"])
    print("\nRESULTADO NO TESTE (temas nunca vistos):")
    print(tabela.to_string(index=False))
    if not args.limite:
        salvar_resultados(tabela)


if __name__ == "__main__":
    main()
