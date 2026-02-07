"""Tests for Chunk Management Agent."""

import pytest
import tempfile
from pathlib import Path
from rag_ma.agents.chunk_manager import ChunkManagerAgent
from rag_ma.vector_store.interface import VectorStore, DocumentChunk
from rag_ma.embeddings.provider import EmbeddingProvider
from rag_ma.utils.chunking import TextChunker
from rag_ma.config import ChunkingConfig


class MockVectorStore(VectorStore):
    """Mock vector store for testing."""

    def __init__(self):
        self.stored_chunks = []
        self.stored_embeddings = []

    def add_chunks(self, chunks, embeddings):
        self.stored_chunks.extend(chunks)
        self.stored_embeddings.extend(embeddings)

    def search(self, query_embedding, top_k=5, filters=None):
        return []

    def delete_document(self, document_id):
        self.stored_chunks = [c for c in self.stored_chunks if c.document_id != document_id]

    def get_stats(self):
        return {"total_chunks": len(self.stored_chunks)}


class MockEmbeddingProvider(EmbeddingProvider):
    """Mock embedding provider for testing."""

    def embed_text(self, text):
        return [0.1] * 384

    def embed_batch(self, texts):
        return [[0.1] * 384] * len(texts)


def test_chunk_manager_ingest_text():
    """Test text ingestion."""
    vector_store = MockVectorStore()
    embedding_provider = MockEmbeddingProvider()
    chunker = TextChunker(ChunkingConfig(chunk_size=100, chunk_overlap=20))

    manager = ChunkManagerAgent(vector_store, embedding_provider, chunker)

    text = "This is a test document. " * 10
    num_chunks = manager.ingest_text(text, document_id="test_doc")

    assert num_chunks > 0
    assert len(vector_store.stored_chunks) == num_chunks
    assert all(c.document_id == "test_doc" for c in vector_store.stored_chunks)


def test_chunk_manager_ingest_file():
    """Test file ingestion."""
    vector_store = MockVectorStore()
    embedding_provider = MockEmbeddingProvider()
    chunker = TextChunker(ChunkingConfig(chunk_size=100, chunk_overlap=20))

    manager = ChunkManagerAgent(vector_store, embedding_provider, chunker)

    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("This is a test file. " * 10)
        temp_path = f.name

    try:
        num_chunks = manager.ingest(temp_path, document_id="test_file")
        assert num_chunks > 0
        assert len(vector_store.stored_chunks) == num_chunks
    finally:
        Path(temp_path).unlink()


def test_chunk_manager_delete_document():
    """Test document deletion."""
    vector_store = MockVectorStore()
    embedding_provider = MockEmbeddingProvider()
    chunker = TextChunker(ChunkingConfig(chunk_size=100, chunk_overlap=20))

    manager = ChunkManagerAgent(vector_store, embedding_provider, chunker)

    # Ingest a document
    manager.ingest_text("Test content", document_id="doc_to_delete")
    assert len(vector_store.stored_chunks) > 0

    # Delete it
    manager.delete_document("doc_to_delete")
    assert len(vector_store.stored_chunks) == 0

