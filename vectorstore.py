from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_ollama import OllamaEmbeddings
import os 


from ingestion import load_pdfs, split_documents


def get_embeddings(model_name: str = "bge-m3"):
    """Initialise le modèle local d'embeddings via Ollama."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return OllamaEmbeddings(model=model_name, base_url=base_url)


def build_vectorstore(chunks, embeddings, metric: str = "l2"):
    """Crée une base FAISS en distance L2 ou en similarité cosinus."""
    if metric == "cosine":
            # bge-m3 produit déjà des vecteurs normalisés (norme 1),
            # donc le produit scalaire (MAX_INNER_PRODUCT) vaut exactement la similarité cosinus.
            return FAISS.from_documents(
                chunks,
                embeddings,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
    return FAISS.from_documents(
        chunks,
        embeddings,
        distance_strategy=DistanceStrategy.EUCLIDEAN_DISTANCE,
    )


def save_or_load_vectorstore(
    chunks=None,
    index_dir: str = "faiss_index",
    metric: str = "l2",
    model_name: str = "bge-m3",
):
    """Charge l'index FAISS s'il existe déjà, sinon le crée et le sauvegarde."""
    embeddings = get_embeddings(model_name)
    index_path = Path(index_dir) / metric

    if index_path.exists():
        return FAISS.load_local(
            str(index_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if chunks is None:
        pages = load_pdfs("docs")
        chunks = split_documents(pages)

    vectorstore = build_vectorstore(chunks, embeddings, metric=metric)
    vectorstore.save_local(str(index_path))
    return vectorstore


if __name__ == "__main__":
    question = "Quelle est la formation et la mobilité de Malick ?"

    for metric in ("l2", "cosine"):
        vs = save_or_load_vectorstore(metric=metric)
        results = vs.similarity_search_with_score(question, k=4)
        print(f"\n=== Recherche FAISS ({metric.upper()}) ===")
        for doc, score in results:
            source = Path(doc.metadata.get("source", "?")).name
            page = doc.metadata.get("page_label", doc.metadata.get("page", "?"))
            print(f"- [{score:.3f}] {source} (page {page})")