"""Página principal: o aluno informa o tema e a redação e recebe a nota estimada de cada competência."""

import pandas as pd
import streamlit as st

from redacao.avaliacao import arredondar_nota
from redacao.config import ARQUIVO_RESULTADOS, COMPETENCIAS, NOMES_COMPETENCIAS, PASTA_MODELO_TREINADO
from redacao.entrada import montar_entrada

MINIMO_PALAVRAS = 50


@st.cache_resource(show_spinner="Carregando o modelo (leva cerca de 1 minuto na primeira vez)...")
def _carregar():
    import torch

    from redacao.modelo import carregar_modelo_treinado, carregar_tokenizador

    if not torch.cuda.is_available() or not (PASTA_MODELO_TREINADO / "adapter_model.safetensors").exists():
        raise RuntimeError("corretor indisponível")
    tokenizador = carregar_tokenizador()
    return carregar_modelo_treinado(PASTA_MODELO_TREINADO, tokenizador), tokenizador


@st.cache_data
def _margens() -> dict[str, float]:
    """Erro médio de cada competência no conjunto de teste, usado como margem da estimativa."""
    if not ARQUIVO_RESULTADOS.exists():
        return {}
    resultados = pd.read_csv(ARQUIVO_RESULTADOS)
    qwen = resultados[resultados.modelo == "qwen3_qlora"].set_index("competencia")
    return qwen.erro_medio.to_dict()


def _mostrar_resultado(notas: dict[str, int], margens: dict[str, float]) -> None:
    total = sum(notas.values())
    st.subheader("Nota estimada")
    texto_margem = f" (erro médio do modelo: ±{margens['total']:.0f})" if "total" in margens else ""
    st.metric("Nota total", f"{total} / 1000", help=f"Soma das cinco competências{texto_margem}.")
    for competencia in COMPETENCIAS:
        nota = notas[competencia]
        rotulo = f"**{competencia.upper()} · {NOMES_COMPETENCIAS[competencia]}**"
        margem = f" · erro médio ±{margens[competencia]:.0f}" if competencia in margens else ""
        st.markdown(f"{rotulo}: {nota} / 200{margem}")
        st.progress(nota / 200)
    st.caption(
        "A nota é uma estimativa de um modelo treinado com redações corrigidas por humanos. "
        "Em redações de temas que ele nunca viu, ele erra em média os pontos indicados em cada competência. "
        "Use como referência para treinar, não como nota oficial."
    )


def pagina_corrigir() -> None:
    st.title("✍️ Nota da redação do ENEM")
    st.markdown(
        "Informe o **tema** e cole a sua **redação**. Um modelo de linguagem estima a nota de cada uma das "
        "**cinco competências** do ENEM (0 a 200 cada). Dúvidas? Veja **Como usar**."
    )

    with st.form("redacao"):
        tema = st.text_input(
            "Tema da redação", placeholder="Ex.: Desafios para a valorização de comunidades tradicionais"
        )
        texto = st.text_area("Redação", height=380, placeholder="Cole aqui o texto, com os parágrafos separados.")
        enviar = st.form_submit_button("Estimar nota", type="primary", use_container_width=True)

    if not enviar:
        return
    palavras = len(texto.split())
    if not tema.strip():
        st.warning("Informe o tema da redação.")
        return
    if palavras < MINIMO_PALAVRAS:
        st.warning(f"A redação tem {palavras} palavras. Cole um texto com pelo menos {MINIMO_PALAVRAS} palavras.")
        return

    try:
        modelo, tokenizador = _carregar()
    except RuntimeError:
        st.error(
            "O corretor não está disponível neste computador no momento. "
            "Quem estiver instalando o projeto encontra os requisitos na **Área do programador**."
        )
        return

    from redacao.modelo import prever

    with st.spinner("Lendo a redação..."):
        previstas = prever(modelo, tokenizador, [montar_entrada(tema, texto)])
    notas = {c: int(arredondar_nota(previstas[c].to_numpy())[0]) for c in COMPETENCIAS}
    _mostrar_resultado(notas, _margens())
