import time
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter

KNOWLEDGE_BASE_DIR = Path(__file__).parent.parent / "knowledge_base"
CHROMA_PERSIST_DIR = str(Path(__file__).parent.parent / "chroma_db")
COLLECTION_NAME = "knowledge_base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def build_index() -> None:
    t0 = time.perf_counter()

    docs = load_documents(KNOWLEDGE_BASE_DIR)
    print(f"Loaded {len(docs)} documents from '{KNOWLEDGE_BASE_DIR}/'")

    texts, metadatas = split_documents(docs)
    print(f"Split into {len(texts)} chunks "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"chunk_{i}" for i in range(len(texts))]
    collection.add(documents=texts, metadatas=metadatas, ids=ids)

    elapsed = time.perf_counter() - t0
    print(f"Index built and persisted to '{CHROMA_PERSIST_DIR}/' "
          f"in {elapsed:.1f}s")
    print(f"Total chunks in collection: {collection.count()}")


def load_documents(kb_dir: Path) -> list[dict]:
    """Read all .md files and return list of {source, text} dicts."""
    docs = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append({"source": path.name, "text": text})
    return docs


def split_documents(docs: list[dict]) -> tuple[list[str], list[dict]]:
    """Split documents into chunks; return (texts, metadatas)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    texts, metadatas = [], []
    for doc in docs:
        chunks = splitter.split_text(doc["text"])
        for idx, chunk in enumerate(chunks):
            texts.append(chunk)
            metadatas.append({"source": doc["source"], "chunk_id": idx})
    return texts, metadatas


if __name__ == "__main__":
    build_index()
