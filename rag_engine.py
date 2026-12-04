from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

BASE = Path(__file__).parent
STORE = BASE / "vector_store"
def answer(question: str, k: int = 4):
    if not STORE.exists():
        raise RuntimeError("Vector index not found. Run: python ingest.py")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(str(STORE), embeddings, allow_dangerous_deserialization=True)
    docs = db.similarity_search(question, k=k)
    context = "\n\n".join(d.page_content for d in docs)
    llm = Ollama(model="llama3.2", temperature=0)
    prompt = (
        "Answer the question using only the context. If the answer is not in the context, "
        "say you cannot find it in the provided documents. Do not invent facts.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    return {"answer": llm.invoke(prompt), "sources": [d.metadata for d in docs], "context": context}
