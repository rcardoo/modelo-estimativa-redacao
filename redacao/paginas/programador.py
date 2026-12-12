"""Página "Área do programador": dados, modelo, treino, avaliação, resultados e como rodar."""

import pandas as pd
import streamlit as st

from redacao.config import ARQUIVO_RESULTADOS, AUTOR, NOMES_COMPETENCIAS, URL_AUTOR

NOMES_MODELOS = {"referencia_media": "Chutar a nota média", "qwen3_qlora": "Qwen3-1.7B ajustado"}


def _tabela_resultados() -> pd.DataFrame | None:
    if not ARQUIVO_RESULTADOS.exists():
        return None
    resultados = pd.read_csv(ARQUIVO_RESULTADOS)
    resultados["modelo"] = resultados.modelo.map(NOMES_MODELOS)
    rotulos = {c: f"{c.upper()} · {nome}" for c, nome in NOMES_COMPETENCIAS.items()} | {"total": "Nota total"}
    resultados["competencia"] = resultados.competencia.map(rotulos)
    tabela = resultados.pivot(index="competencia", columns="modelo", values="erro_medio").loc[list(rotulos.values())]
    tabela = tabela[list(NOMES_MODELOS.values())]
    tabela.index.name = "Erro médio (pontos)"
    tabela.columns.name = None
    qwk = resultados.pivot(index="competencia", columns="modelo", values="qwk").loc[list(rotulos.values())]
    tabela["Concordância (QWK) do modelo"] = qwk[NOMES_MODELOS["qwen3_qlora"]]
    return tabela.map(lambda v: f"{v:.2f}".replace(".", ",") if v < 1 else f"{v:.0f}")


def pagina_programador() -> None:
    st.title("🧑‍💻 Área do programador")
    st.markdown("""
Projeto de estudo de **Aprendizado de Máquina supervisionado**: regressão das cinco notas de competência da
redação do ENEM a partir do texto, com ajuste fino de um modelo de linguagem.
""")

    st.header("Dados")
    st.markdown("""
- **Fonte:** Essay-BR estendido ([Marinho, Anchiêta e Moura, 2022](https://github.com/lplnufpi/essay-br),
  licença MIT). São 6.577 redações sobre 151 temas, com as notas C1 a C5 dadas por corretores.
- **Limpeza:** remoção de 10 redações vazias e 12 duplicadas, sobrando **6.564**. Em 933 trechos, o site de
  origem gravou a palavra do aluno seguida da correção ("pintava pintavam"). Uma expressão regular mantém só a
  primeira forma, preservando o erro do aluno.
- **Separação por tema** (semente 42): 105 temas e 4.645 redações no treino, 23 temas e 976 redações na
  validação, 23 temas e 943 redações no teste. Nenhum tema aparece em mais de um conjunto.
- **Por que por tema:** a nota média varia muito entre temas (de 325 a 787). Com sorteio de redações, o modelo
  poderia associar tema a nota, e o teste ficaria otimista.
""")

    st.header("Modelo e treino")
    st.markdown("""
| Item | Valor |
|---|---|
| Modelo base | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0) |
| Cabeça | regressão com 5 saídas (`AutoModelForSequenceClassification`, alvo = nota / 200) |
| Entrada | `Tema: <título>` + `Redação:` + texto, sem truncamento (máx. ~1.400 tokens no corpus) |
| Quantização | 4 bits NF4 com dupla quantização, cálculo em bfloat16 (bitsandbytes) |
| LoRA | rank 16, alpha 32, dropout 0,05, em `q/k/v/o_proj` e `gate/up/down_proj`: 17,4 M parâmetros treináveis (1%) |
| Otimização | AdamW, taxa 5e-5, 5% de aquecimento e decaimento linear, acumulação de 8, 1 época, MSE |
| Memória | pico de ~2,2 GB de VRAM na maior redação, com gradient checkpointing |
| Tempo | ~71 min de treino numa RTX 3050 Laptop de 4 GB |
| Pós-processamento | arredondamento para o múltiplo de 40 mais próximo, limitado a [0, 200] |
""")

    st.header("Resultados no teste")
    st.markdown("943 redações de 23 temas nunca vistos. A referência é prever sempre a média do treino.")
    tabela = _tabela_resultados()
    if tabela is not None:
        st.dataframe(tabela, use_container_width=True)
    st.markdown("""
- O erro na nota total cai de **172** para **136** pontos (cerca de 21%).
- **QWK** é o kappa quadrático ponderado, a métrica usual em correção automática de redações. O valor 0,42 indica
  concordância moderada; entre corretores humanos, costuma ficar entre 0,6 e 0,8.
- As previsões são comprimidas em direção à média, porque as notas extremas são raras nos dados.
- Com 23 temas por conjunto, a variância entre sorteios de temas é alta: na validação, o modelo empatou com a
  referência. Os números devem ser lidos como uma estimativa com incerteza.
""")

    st.header("Como rodar")
    st.markdown("""
É preciso Python 3.12+ e uma **GPU NVIDIA com CUDA e pelo menos 4 GB de VRAM** (exigência da quantização em
4 bits do bitsandbytes). O modelo base, de cerca de 4 GB, é baixado do Hugging Face na primeira execução.
""")
    st.code(
        "pip install -r requirements.txt\n"
        "python -m redacao.dados     # baixa, limpa e separa por tema\n"
        "python -m redacao.treino    # treina e avalia no teste\n"
        "streamlit run app.py        # abre o app",
        language="bash",
    )
    st.markdown("Os testes (`pytest`) cobrem limpeza, separação, formato da entrada e métricas, e rodam sem GPU.")

    st.markdown(f"Código de **[{AUTOR}]({URL_AUTOR})** sob licença MIT.")
