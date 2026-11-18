"""Embeddings and the Chroma vector store holding resume chunks."""

from __future__ import annotations

import uuid

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def default_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embeddings:
    """Free, local sentence-transformer embeddings (downloaded once on first run)."""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})


def build_vector_store(docs, embeddings: Embeddings, persist_directory: str | None = None) -> Chroma:
    """Embed resume chunks into Chroma using cosine similarity.

    Each call uses a fresh collection, so screening runs never mix candidates.
    """
    store = Chroma(
        collection_name=f"resumes_{uuid.uuid4().hex[:8]}",
        embedding_function=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    if docs:
        store.add_documents(docs)
    return store
