import shutil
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

    st.divider()
    st.subheader("📄 Ajouter des PDF")
    uploaded_files = st.file_uploader(
        "Sélectionner un ou plusieurs PDF",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Indexer les nouveaux PDF", use_container_width=True):
        docs_dir = Path("docs")
        docs_dir.mkdir(exist_ok=True)
        for file in uploaded_files:
            (docs_dir / file.name).write_bytes(file.getbuffer())

        if Path("faiss_index").exists():
            shutil.rmtree("faiss_index")
        st.cache_resource.clear()
        st.success(f"{len(uploaded_files)} PDF ajouté(s) !")
        st.rerun()

try:
    vs = load_vectorstore(metric)
except FileNotFoundError:
    st.info("Ajoute au moins un fichier PDF dans le menu à gauche pour démarrer.")
    st.stop()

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
        with st.spinner("Recherche dans les documents et réflexion..."):
            stream, results = ask_rag(question, vs, k=k)
            first_token = next(stream, "")

        def full_stream():
            if first_token:
                yield first_token
            yield from stream

        answer = st.write_stream(full_stream())

        with st.expander(f"🔎 Sources sélectionnées ({metric.upper()})"):
            for doc, score in results:
                source = Path(doc.metadata.get("source", "?")).name
                page = doc.metadata.get("page_label", doc.metadata.get("page", "?"))
                st.markdown(f"- **`[{score:.3f}]`** `{source}` (page {page})")

    st.session_state.messages.append({"role": "assistant", "content": answer})