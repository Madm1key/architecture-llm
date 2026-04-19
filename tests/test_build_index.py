from pathlib import Path

import chromadb
import pytest
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from src.core.build_index import (
    build_index,
    COLLECTION_NAME,
    KNOWLEDGE_BASE_DIR,
    CHROMA_PERSIST_DIR,
    load_documents,
)


@pytest.fixture(scope="module")
def kb_collection() -> Collection:
    if not (Path(CHROMA_PERSIST_DIR) / "chroma.sqlite3").exists():
        build_index()

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=ONNXMiniLM_L6_V2())


def test_collection_is_non_empty(kb_collection: Collection) -> None:
    docs = load_documents(KNOWLEDGE_BASE_DIR)
    assert kb_collection.count() >= len(docs)


def test_wildshaper_shapeshifting_query(kb_collection: Collection) -> None:
    results = kb_collection.query(
        query_texts=["shapeshifting hybrid class that performs tanking healing and damage by shifting forms"],
        n_results=3,
    )
    combined = " ".join(results["documents"][0])
    assert "wildshaper" in combined.lower()


def test_wildshaper_source_metadata(kb_collection: Collection) -> None:
    results = kb_collection.query(
        query_texts=["shapeshifting hybrid class that can tank heal and deal damage"],
        n_results=1,
    )
    assert results["metadatas"][0][0]["source"] == "druid.md"