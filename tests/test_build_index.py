import chromadb
import pytest
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.build_index import (
    EMBEDDING_MODEL,
    split_documents,
)


@pytest.fixture(scope="module")
def small_collection():
    """Build an ephemeral ChromaDB collection from two tiny documents."""
    docs = [
        {
            "source": "wildshaper.md",
            "text": (
                "The Wildshaper is a rare class that allows its members to "
                "transform into beasts. Only members of the Sylvan and Feral "
                "races may become Wildshapers."
            ),
        },
        {
            "source": "rockforged.md",
            "text": (
                "The Rockforged were created by the ancient Titans, who forged "
                "them from living stone deep beneath the mountain roots."
            ),
        },
    ]
    texts, metadatas = split_documents(docs)

    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name="test_kb",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [f"chunk_{i}" for i in range(len(texts))]
    collection.add(documents=texts, metadatas=metadatas, ids=ids)
    return collection


def test_collection_chunk_count(small_collection) -> None:
    assert small_collection.count() == 2


def test_query_wildshaper_returns_result(small_collection) -> None:
    results = small_collection.query(
        query_texts=["What is the Wildshaper class?"], n_results=1
    )
    docs = results["documents"][0]
    assert len(docs) == 1
    assert "Wildshaper" in docs[0]


def test_query_rockforged_returns_result(small_collection) -> None:
    results = small_collection.query(
        query_texts=["How were the Rockforged created by the Titans?"], n_results=1
    )
    docs = results["documents"][0]
    assert len(docs) == 1
    assert "Rockforged" in docs[0]


def test_query_metadata_has_source(small_collection) -> None:
    results = small_collection.query(
        query_texts=["Wildshaper"], n_results=1
    )
    meta = results["metadatas"][0][0]
    assert "source" in meta
    assert "chunk_id" in meta
