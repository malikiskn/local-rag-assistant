from pathlib import Path
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
import os

from vectorstore import save_or_load_vectorstore


PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    (
        "system",
        "Tu es un assistant documentaire rigoureux. "
        "Réponds UNIQUEMENT à partir des extraits fournis dans le contexte ci-dessous. "
        "Si l'information n'apparaît pas dans le contexte, dis clairement que tu ne la trouves pas dans les documents, sans citer de source. "
        "Sinon, cite systématiquement tes sources entre crochets sous la forme (nom_du_fichier, p. X). "        
        "Réponds dans la même langue que la question.",
    ),
    (
        "human",
        "Contexte :\n{context}\n\nQuestion : {question}",
    ),
])


def format_context(results) -> str:
    """Transforme les chunks FAISS en un seul texte lisible avec leurs sources."""
    blocks = []
    for doc, _score in results:
        source = Path(doc.metadata.get("source", "?")).name
        page = doc.metadata.get("page_label", doc.metadata.get("page", "?"))
        blocks.append(f"Document : {source} | Page : {page}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def build_rag_chain(model_name: str = "qwen2.5:7b", temperature: float = 0.0):
    """Assemble la chaîne LangChain : Prompt -> LLM -> Texte brut."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm = ChatOllama(model=model_name, temperature=temperature, base_url=base_url)    
    return PROMPT_TEMPLATE | llm | StrOutputParser()


def ask_rag(question: str, vectorstore, k: int = 4, model_name: str = "qwen2.5:7b"):
    """Recherche les meilleurs chunks puis renvoie le flux de réponse et les sources."""
    results = vectorstore.similarity_search_with_score(question, k=k)
    context = format_context(results)
    chain = build_rag_chain(model_name=model_name)
    stream = chain.stream({"context": context, "question": question})
    return stream, results


if __name__ == "__main__":
    vs = save_or_load_vectorstore(metric="cosine")
    question = input("\n❓ Ta question : ")

    stream, results = ask_rag(question, vs, k=4)

    print("\n🔎 Chunks sélectionnés (Similarité Cosinus) :")
    for doc, score in results:
        source = Path(doc.metadata.get("source", "?")).name
        page = doc.metadata.get("page_label", doc.metadata.get("page", "?"))
        print(f"- [{score:.3f}] {source} (page {page})")

    print("\n💬 Réponse de Qwen2.5 :")
    for token in stream:
        print(token, end="", flush=True)
    print("\n")