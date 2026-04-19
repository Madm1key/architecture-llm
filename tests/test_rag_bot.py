import pytest
from chromadb.api.models.Collection import Collection

from src.core.rag_bot import get_collection, retrieve


@pytest.fixture(scope="module")
def collection() -> Collection:
    return get_collection()


def test_retrieve_returns_chunks(collection: Collection) -> None:
    chunks = retrieve(collection, "What is a Wildshaper?")
    assert chunks
    assert all(isinstance(c["text"], str) for c in chunks)
    assert all(len(c["text"]) > 0 for c in chunks)
    assert all("source" in c for c in chunks)


def test_retrieve_wildshaper_from_druid(collection: Collection) -> None:
    chunks = retrieve(collection, "shapeshifting hybrid class tanking healing damage", k=1)
    assert chunks[0]["source"] == "druid.md"


def test_retrieve_returns_metadata(collection: Collection) -> None:
    chunks = retrieve(collection, "death knight runebound")
    assert all("chunk_id" in c for c in chunks)