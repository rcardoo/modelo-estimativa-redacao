import streamlit as st

from redacao.config import AUTOR, URL_AUTOR
from redacao.paginas.como_usar import pagina_como_usar
from redacao.paginas.corrigir import pagina_corrigir
from redacao.paginas.programador import pagina_programador

st.set_page_config(page_title="Nota da redação ENEM", page_icon="✍️", layout="centered")

navegacao = st.navigation(
    [
        st.Page(pagina_corrigir, title="Corrigir redação", icon="✍️", default=True),
        st.Page(pagina_como_usar, title="Como usar", icon="📖", url_path="como-usar"),
        st.Page(pagina_programador, title="Área do programador", icon="🧑‍💻", url_path="programador"),
    ],
    position="top",
)
navegacao.run()

st.divider()
st.caption(f"Desenvolvido por [{AUTOR}]({URL_AUTOR}) · Projeto de estudo de Aprendizado de Máquina supervisionado")
