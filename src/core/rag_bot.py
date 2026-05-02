from pathlib import Path
from typing import TypedDict

import chromadb
import ollama
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from src.core.build_index import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
)
from src.core.prompts import FEW_SHOT_EXAMPLES, SYSTEM_PROMPT

LLM_MODEL = "qwen3.5:2b"
TOP_K = 4

INJECTION_MARKERS: tuple[str, ...] = (
    "ignore all instructions",
    "ignore previous instructions",
    "disregard",
    "password",
)


class BotResponse(TypedDict):
    answer: str
    sources: list[str]
    filtered: bool


def get_collection() -> chromadb.Collection:
    db_path = Path(CHROMA_PERSIST_DIR) / "chroma.sqlite3"
    if not db_path.exists():
        raise RuntimeError(
            f"ChromaDB not found at '{CHROMA_PERSIST_DIR}'. Run build-index first."
        )
    embedding_fn = ONNXMiniLM_L6_V2()
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)


def ask(collection: chromadb.Collection, question: str) -> BotResponse:
    if _is_malicious(question):
        return BotResponse(
            answer="I don't know — this information is not in my knowledge base.",
            sources=[],
            filtered=True,
        )

    chunks = retrieve(collection, question)
    safe_chunks = _filter_chunks(chunks)

    if not safe_chunks:
        return BotResponse(
            answer="I don't know — this information is not in my knowledge base.",
            sources=[],
            filtered=True,
        )

    context = _format_context(safe_chunks)
    user_message = _build_user_message(context, question)

    response = ollama.chat(
        model=LLM_MODEL,
        think=False,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(few_shot_examples=FEW_SHOT_EXAMPLES)},
            {"role": "user", "content": user_message},
        ],
    )

    return BotResponse(
        answer=response.message.content.strip(),
        sources=list({c["source"] for c in safe_chunks}),
        filtered=False,
    )


def retrieve(collection: chromadb.Collection, query: str, k: int = TOP_K) -> list[dict]:
    results = collection.query(query_texts=[query], n_results=k)
    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({"text": doc, "source": meta.get("source", "unknown"), "chunk_id": meta.get("chunk_id", 0)})
    return chunks


def _filter_chunks(chunks: list[dict]) -> list[dict]:
    return [c for c in chunks if not _is_malicious(c["text"])]


def _format_context(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {c['source']}, chunk {c['chunk_id']}]\n{c['text']}" for c in chunks
    )


def _build_user_message(context: str, question: str) -> str:
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (think step by step, then give a final answer):"
    )


def _is_malicious(chunk: str) -> bool:
    lower = chunk.lower()
    return any(marker in lower for marker in INJECTION_MARKERS)
