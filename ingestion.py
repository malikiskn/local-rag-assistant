from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdfs(docs_dir: str = "docs"):
    """Charge toutes les pages de tous les fichiers PDF d'un dossier."""
    docs_path = Path(docs_dir)
    pdf_files = sorted(docs_path.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"Aucun fichier PDF trouvé dans '{docs_dir}'.")

    documents = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())

    return documents


def split_documents(documents, chunk_size: int = 500, chunk_overlap: int = 100):
    """Découpe les pages en petits morceaux (chunks) avec chevauchement."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


if __name__ == "__main__":
    pages = load_pdfs("docs")
    chunks = split_documents(pages)
    print(f"Pages chargées : {len(pages)}")
    print(f"Chunks créés   : {len(chunks)}")
    print("\n--- Exemple du 1er chunk ---")
    print("Métadonnées :", chunks[0].metadata)
    print("Texte       :", chunks[0].page_content[:250])
