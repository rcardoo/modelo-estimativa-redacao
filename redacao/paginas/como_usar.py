"""Página "Como usar": passo a passo para o aluno e o que esperar da nota."""

import streamlit as st

from redacao.config import NOMES_COMPETENCIAS


def pagina_como_usar() -> None:
    st.title("📖 Como usar")
    st.info(
        "Este é um **projeto de estudo**. Ele não tem ligação com o INEP nem com o MEC, e a nota mostrada é uma "
        "**estimativa** para ajudar você a treinar, não a nota oficial do ENEM.",
        icon="🎓",
    )

    st.header("Passo a passo")
    st.markdown("""
1. Na página **Corrigir redação**, escreva o **tema** da sua redação, do jeito que ele aparece na proposta.
2. Cole o **texto da redação**, com os parágrafos separados por uma linha.
3. Clique em **Estimar nota**. Na primeira vez, pode levar alguns segundos a mais; depois, a nota sai na hora.
4. Veja a nota de cada competência e a nota total.
""")

    st.header("O que cada competência avalia")
    descricoes = {
        "c1": "ortografia, acentuação, concordância e pontuação.",
        "c2": "se o texto trata do tema proposto e segue a estrutura dissertativo-argumentativa.",
        "c3": "se os argumentos são bem escolhidos e organizados para defender um ponto de vista.",
        "c4": "se as ideias estão bem ligadas, com conectivos e retomadas adequadas.",
        "c5": "se há uma proposta para resolver o problema, com agente, ação, meio, finalidade e detalhamento.",
    }
    st.markdown("\n".join(f"- **{c.upper()} · {nome}:** {descricoes[c]}" for c, nome in NOMES_COMPETENCIAS.items()))
    st.caption("Cada competência vale de 0 a 200 pontos, de 40 em 40. A nota total vai de 0 a 1000.")

    st.header("Como entender a nota")
    st.markdown("""
- A nota vem de um programa que **aprendeu com milhares de redações** já corrigidas por pessoas.
- Ao lado de cada competência aparece o **erro médio**: o quanto, em média, a estimativa costuma ficar longe da
  nota de um corretor. Por exemplo, "±28" quer dizer que a nota real costuma estar até uns 28 pontos acima ou
  abaixo.
- Use a nota para **comparar versões** do seu texto e perceber em que competência você pode melhorar.
""")

    st.header("Limitações")
    st.markdown("""
- **Não substitui um corretor.** A nota é uma estimativa e pode errar, principalmente em redações muito boas ou
  muito fracas: o programa tende a dar notas mais perto do meio da escala.
- **A proposta de intervenção (C5)** é a competência em que ele mais erra.
- **Ele não explica a nota.** Ele mostra quanto, mas não aponta os erros no texto. Para isso, peça a correção de
  um professor.
- **Redações fora do formato do ENEM**, como textos muito curtos, poemas ou cartas, podem receber notas sem sentido.
""")

    st.header("Privacidade")
    st.markdown("A redação é usada só para calcular a nota e **não é guardada**.")

    st.caption("Quer saber como o modelo foi feito? Veja a **Área do programador**.")
