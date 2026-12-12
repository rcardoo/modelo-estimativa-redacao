"""Página "Área do programador": dados, modelos, treino, avaliação, resultados e como rodar."""

import pandas as pd
import streamlit as st

from redacao.config import ARQUIVO_RESULTADOS, AUTOR, NOME_MODELO, NOMES_COMPETENCIAS, URL_AUTOR

NOMES_MODELOS = {
    "referencia_media": "Chutar a média",
    "qwen3_qlora": "Qwen3-1.7B (QLoRA)",
    NOME_MODELO: "mmBERT-small (em uso)",
}


def _tabela(valor: str) -> pd.DataFrame | None:
    if not ARQUIVO_RESULTADOS.exists():
        return None
    resultados = pd.read_csv(ARQUIVO_RESULTADOS)
    resultados = resultados[resultados.modelo.isin(NOMES_MODELOS)]
    rotulos = {c: f"{c.upper()} · {nome}" for c, nome in NOMES_COMPETENCIAS.items()} | {"total": "Nota total"}
    tabela = resultados.pivot(index="competencia", columns="modelo", values=valor)
    tabela = tabela.loc[list(rotulos), [m for m in NOMES_MODELOS if m in tabela.columns]]
    tabela.index = tabela.index.map(rotulos)
    tabela = tabela.rename(columns=NOMES_MODELOS)
    tabela.index.name = None
    tabela.columns.name = None
    if valor == "qwk":
        return tabela.drop(columns=NOMES_MODELOS["referencia_media"]).map(lambda v: f"{v:.2f}".replace(".", ","))
    return tabela.map(lambda v: f"{v:.0f}")


def pagina_programador() -> None:
    st.title("🧑‍💻 Área do programador")
    st.markdown("""
Projeto de estudo de **Aprendizado de Máquina supervisionado**: regressão das cinco notas de competência da
redação do ENEM a partir do texto, com ajuste fino de modelos de linguagem.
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

    st.header("Dois modelos, o mesmo teste")
    st.markdown("""
O projeto tem duas versões, treinadas com os mesmos dados e avaliadas no mesmo teste:

| | mmBERT-small (esta versão) | Qwen3-1.7B (branch `main`) |
|---|---|---|
| Tipo | codificador (lê e pontua) | decodificador (modelo generativo) |
| Parâmetros | 140 milhões | 1,7 bilhão |
| Ajuste | fine-tuning completo | QLoRA: 4 bits + adaptadores LoRA (1% dos parâmetros) |
| Precisa de GPU para usar? | **não** | sim (NVIDIA, por causa dos 4 bits) |
| Tempo de treino (RTX 3050 4 GB) | ~40 min (4 épocas de ~9 min) | ~71 min (1 época) |
| Tempo por redação | ~0,04 s na GPU, ~0,2 s na CPU (ONNX) | ~0,3 s na GPU |

**Por que usar o menor:** com um erro parecido, ele roda em qualquer computador e até **dentro do navegador**,
o que permite deixar o corretor online sem servidor com placa de vídeo. O Qwen continua disponível na branch
`main` para quem quiser comparar.
""")

    st.header("Resultados no teste")
    st.markdown("943 redações de 23 temas nunca vistos. A referência é prever sempre a média do treino.")
    st.markdown("**Erro médio (pontos)**")
    erro = _tabela("erro_medio")
    if erro is not None:
        st.dataframe(erro, use_container_width=True)
    st.markdown("**Concordância com os corretores (QWK)**")
    qwk = _tabela("qwk")
    if qwk is not None:
        st.dataframe(qwk, use_container_width=True)
    st.markdown("""
- O mmBERT-small erra **142** pontos na nota total, contra **136** do Qwen e **172** do chute, e tem o maior QWK
  (0,43). Ele empata ou ganha nas competências C1 a C4.
- **C5 (proposta de intervenção)** é o ponto fraco: o modelo subestima essa competência nos temas do teste, que
  têm notas de C5 mais altas que as do treino (média 129 contra 115).
- **QWK** é o kappa quadrático ponderado, a métrica usual em correção automática de redações. Valores em torno de
  0,4 indicam concordância moderada; entre corretores humanos, costumam ficar entre 0,6 e 0,8.
- As previsões ficam comprimidas em direção à média, porque as notas extremas são raras nos dados.
""")

    st.header("Modelo em uso: mmBERT-small")
    st.markdown("""
| Item | Valor |
|---|---|
| Modelo base | [jhu-clsp/mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT), arquitetura ModernBERT |
| Cabeça | regressão com 5 saídas, média dos tokens (alvo = nota / 200) |
| Entrada | `Tema: <título>` + `Redação:` + texto, sem truncamento (até 8.192 tokens; máx. ~1.450 no corpus) |
| Otimização | AdamW, taxa 3e-5, 5% de aquecimento e decaimento linear, acumulação de 8, MSE, cálculo em bfloat16 |
| Épocas | até 4, guardando a de menor erro na validação (parada antecipada: a 3ª) |
| Memória | pico de ~2,7 GB de VRAM na maior redação |
| Pós-processamento | arredondamento para o múltiplo de 40 mais próximo, limitado a [0, 200] |
""")

    st.header("Versão para o navegador")
    st.markdown("""
`python -m redacao.exportar` converte o modelo para **ONNX**, o formato usado pelo
[Transformers.js](https://huggingface.co/docs/transformers.js) para rodar no navegador:

- **Vocabulário em 8 bits:** o arquivo cai de ~560 MB para **~270 MB** sem mudar as notas. No teste, o erro total
  fica em 139,5 e o QWK em 0,44.
- **Camadas internas em precisão completa:** comprimir as multiplicações de matrizes para 8 bits distorce as
  previsões deste modelo.
- **No navegador**, com WebAssembly, a correção leva cerca de 2 segundos e as notas coincidem com as do Python.
""")

    st.header("Como rodar")
    st.markdown("""
Python 3.12+. Uma GPU NVIDIA acelera o treino, mas o app roda só com o processador.
""")
    st.code(
        "pip install -r requirements.txt\n"
        "python -m redacao.dados       # baixa, limpa e separa por tema\n"
        "python -m redacao.treino      # treina e avalia no teste\n"
        "python -m redacao.exportar    # (opcional) gera a versão ONNX para o navegador\n"
        "streamlit run app.py          # abre o app",
        language="bash",
    )
    st.markdown("Os testes (`pytest`) cobrem limpeza, separação, formato da entrada e métricas, e rodam sem GPU.")
    st.markdown(f"Código de **[{AUTOR}]({URL_AUTOR})** sob licença MIT.")
