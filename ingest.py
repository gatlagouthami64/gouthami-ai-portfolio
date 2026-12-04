from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE = Path(__file__).parent
DATA = BASE / "data"
STORE = BASE / "vector_store"
def load_docs():
    docs = []
    for path in DATA.glob("**/*"):
        if path.is_file() and path.suffix.lower() == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs

def main():
    docs = load_docs()
    if not docs:
        raise SystemExit("No documents found. Add PDF/TXT/MD files to the data folder.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(str(STORE))
    print(f"Indexed {len(docs)} documents into {len(chunks)} chunks.")
if __name__ == "__main__":
    main()
