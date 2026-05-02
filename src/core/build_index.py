import shutil
import time
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT_DIR = Path(__file__).parent.parent.parent
KNOWLEDGE_BASE_DIR = ROOT_DIR / "knowledge_base"
CHROMA_PERSIST_DIR = str(ROOT_DIR / "chroma_db")

COLLECTION_NAME = "knowledge_base"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def build_index() -> None:
    t0 = time.perf_counter()

    docs = load_documents(KNOWLEDGE_BASE_DIR)
    print(f"Loaded {len(docs)} documents from '{KNOWLEDGE_BASE_DIR}/'")

    texts, metadatas = split_documents(docs)
    print(f"Split into {len(texts)} chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    collection = _reset_and_create_collection()
    _add_chunks(collection, texts, metadatas)

    elapsed = time.perf_counter() - t0
    print(f"Index built and persisted to '{CHROMA_PERSIST_DIR}' in {elapsed:.1f}s")
    print(f"Total chunks in collection: {collection.count()}")


def load_documents(kb_dir: Path) -> list[dict]:
    docs = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append({"source": path.name, "text": text})
    return docs


def split_documents(docs: list[dict]) -> tuple[list[str], list[dict]]:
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


def _reset_and_create_collection() -> chromadb.Collection:
    chroma_dir = Path(CHROMA_PERSIST_DIR)
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ONNXMiniLM_L6_V2(),
        metadata={"hnsw:space": "cosine"},
    )


def _add_chunks(collection: chromadb.Collection, texts: list[str], metadatas: list[dict]) -> None:
    ids = [f"chunk_{i}" for i in range(len(texts))]
    collection.add(documents=texts, metadatas=metadatas, ids=ids)


if __name__ == "__main__":
    build_index()
