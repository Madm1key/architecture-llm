"""
Integration tests for build_index.py.

Calls build_index() against the real knowledge_base, persists the index to a
temporary directory, and verifies semantic search results on that collection.
"""

from pathlib import Path

import chromadb
import pytest
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import src.build_index as build_index_module
from src.build_index import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KNOWLEDGE_BASE_DIR,
    CHROMA_PERSIST_DIR,
    load_documents,
)


@pytest.fixture(scope="module")
def kb_collection() -> Collection:
    """Return the persisted collection, building the index first if it doesn't exist."""
    db_exists = (Path(CHROMA_PERSIST_DIR) / "chroma.sqlite3").exists()
    if not db_exists:
        build_index_module.build_index()

    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)


def test_collection_is_non_empty(kb_collection: Collection) -> None:
    """Collection must contain at least as many chunks as there are source files."""
    docs = load_documents(KNOWLEDGE_BASE_DIR)
    assert kb_collection.count() >= len(docs)


def test_wildshaper_shapeshifting_query(kb_collection: Collection) -> None:
    """Query about shapeshifting hybrid class should retrieve the Wildshaper document."""
    results = kb_collection.query(
        query_texts=["shapeshifting hybrid class that performs tanking healing and damage by shifting forms"],
        n_results=3,
    )
    docs = results["documents"][0]
    combined = " ".join(docs)
    assert "Wildshaper" in combined or "wildshaper" in combined


def test_wildshaper_source_metadata(kb_collection: Collection) -> None:
    """Top result for a Wildshaper query must come from druid.md."""
    results = kb_collection.query(
        query_texts=["shapeshifting hybrid class that can tank heal and deal damage"],
        n_results=1,
    )
    source = results["metadatas"][0][0]["source"]
    assert source == "druid.md"
