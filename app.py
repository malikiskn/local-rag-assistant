from pathlib import Path
import streamlit as st

from rag_chain import ask_rag
from vectorstore import save_or_load_vectorstore

st.set_page_config(page_title="Local RAG Assistant", page_icon="🤖")
st.title("🤖 Local RAG Assistant")
st.caption("100 % local — LangChain + FAISS + Ollama (bge-m3 & Qwen2.5)")


@st.cache_resource
def load_vectorstore(metric: str):
    """Charge l'index FAISS une seule fois en mémoire pour la métrique choisie."""
    return save_or_load_vectorstore(metric=metric)


with st.sidebar:
    st.header("Paramètres")
    metric = st.selectbox("Métrique FAISS", options=["cosine", "l2"], index=0)
    k = st.slider("Nombre de chunks (k)", min_value=1, max_value=6, value=4)

vs = load_vectorstore(metric)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Pose une question sur tes documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        stream, results = ask_rag(question, vs, k=k)
        answer = st.write_stream(stream)

        with st.expander(f"🔎 Sources sélectionnées ({metric.upper()})"):
            for doc, score in results:
                source = Path(doc.metadata.get("source", "?")).name
                page = doc.metadata.get("page_label", doc.metadata.get("page", "?"))
                st.markdown(f"- **`[{score:.3f}]`** `{source}` (page {page})")

    st.session_state.messages.append({"role": "assistant", "content": answer})