"""Tests for Retriever Agent."""

import pytest
from rag_ma.agents.retriever import RetrieverAgent
from rag_ma.vector_store.interface import VectorStore, DocumentChunk
from rag_ma.embeddings.provider import EmbeddingProvider
from rag_ma.config import RetrievalConfig


class MockVectorStore(VectorStore):
    """Mock vector store for testing."""

    def __init__(self):
        self.chunks = []

    def add_chunks(self, chunks, embeddings):
        self.chunks = chunks

    def search(self, query_embedding, top_k=5, filters=None):
        return self.chunks[:top_k]

    def delete_document(self, document_id):
        self.chunks = [c for c in self.chunks if c.document_id != document_id]

    def get_stats(self):
        return {"total_chunks": len(self.chunks)}


class MockEmbeddingProvider(EmbeddingProvider):
    """Mock embedding provider for testing."""

    def embed_text(self, text):
        # Simple mock: return a fixed embedding
        return [0.1] * 384

    def embed_batch(self, texts):
        return [[0.1] * 384] * len(texts)


def test_retriever_basic():
    """Test basic retrieval functionality."""
    vector_store = MockVectorStore()
    embedding_provider = MockEmbeddingProvider()
    config = RetrievalConfig(top_k=3)

    retriever = RetrieverAgent(vector_store, embedding_provider, config)

    # Add some test chunks
    chunks = [
        DocumentChunk(
            content="This is about AI",
            chunk_id="chunk1",
            document_id="doc1",
            chunk_index=0,
        ),
        DocumentChunk(
            content="This is about machine learning",
            chunk_id="chunk2",
            document_id="doc1",
            chunk_index=1,
        ),
    ]
    vector_store.add_chunks(chunks, [[0.1] * 384] * 2)

    # Retrieve
    results = retriever.retrieve("What is AI?")
    assert len(results) == 2
    assert results[0].content == "This is about AI"


def test_retriever_cache():
    """Test query caching."""
    vector_store = MockVectorStore()
    embedding_provider = MockEmbeddingProvider()
    config = RetrievalConfig(top_k=3)

    retriever = RetrieverAgent(vector_store, embedding_provider, config)

    chunks = [
        DocumentChunk(
            content="Test content",
            chunk_id="chunk1",
            document_id="doc1",
            chunk_index=0,
        )
    ]
    vector_store.add_chunks(chunks, [[0.1] * 384])

    # First retrieval
    results1 = retriever.retrieve("test query")
    # Second retrieval (should use cache)
    results2 = retriever.retrieve("test query")

    assert results1 == results2
    assert len(retriever.query_cache) == 1

