"""Chunk Management Agent for document ingestion and indexing."""

import logging
import uuid
from pathlib import Path
from typing import List, Optional

from rag_ma.vector_store.interface import VectorStore, DocumentChunk
from rag_ma.embeddings.provider import EmbeddingProvider
from rag_ma.utils.chunking import TextChunker
from rag_ma.config import ChunkingConfig

logger = logging.getLogger(__name__)


class ChunkManagerAgent:
    """Agent responsible for ingesting documents and managing the knowledge store."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        chunker: TextChunker,
    ):
        """Initialize Chunk Management Agent.

        Args:
            vector_store: Vector store instance
            embedding_provider: Embedding provider for chunk encoding
            chunker: Text chunker utility
        """
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.chunker = chunker

    def ingest(self, file_path: str, document_id: Optional[str] = None) -> int:
        """Ingest a document file into the knowledge store.

        Args:
            file_path: Path to the document file
            document_id: Optional document ID (generated if not provided)

        Returns:
            Number of chunks created
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        document_id = document_id or str(uuid.uuid4())
        logger.info(f"Ingesting document: {file_path} (ID: {document_id})")

        # Load document content
        content = self._load_document(path)
        logger.debug(f"Loaded document with {len(content)} characters")

        # Chunk the document
        text_chunks = self.chunker.chunk_text(content)
        logger.info(f"Created {len(text_chunks)} chunks from document")

        # Create DocumentChunk objects
        chunks = []
        for i, text_chunk in enumerate(text_chunks):
            chunk = DocumentChunk(
                content=text_chunk,
                chunk_id=f"{document_id}_chunk_{i}",
                document_id=document_id,
                chunk_index=i,
                metadata={"source_file": str(path), "chunk_size": len(text_chunk)},
            )
            chunks.append(chunk)

        # Generate embeddings
        logger.debug("Generating embeddings for chunks...")
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_provider.embed_batch(texts)

        # Store in vector database
        logger.debug("Storing chunks in vector database...")
        self.vector_store.add_chunks(chunks, embeddings)

        logger.info(f"Successfully ingested document with {len(chunks)} chunks")
        return len(chunks)

    def ingest_text(self, text: str, document_id: Optional[str] = None, metadata: Optional[dict] = None) -> int:
        """Ingest raw text into the knowledge store.

        Args:
            text: Raw text content
            document_id: Optional document ID (generated if not provided)
            metadata: Optional metadata to attach to chunks

        Returns:
            Number of chunks created
        """
        document_id = document_id or str(uuid.uuid4())
        logger.info(f"Ingesting text document (ID: {document_id})")

        # Chunk the text
        text_chunks = self.chunker.chunk_text(text)
        logger.info(f"Created {len(text_chunks)} chunks from text")

        # Create DocumentChunk objects
        chunks = []
        for i, text_chunk in enumerate(text_chunks):
            chunk_metadata = metadata.copy() if metadata else {}
            chunk = DocumentChunk(
                content=text_chunk,
                chunk_id=f"{document_id}_chunk_{i}",
                document_id=document_id,
                chunk_index=i,
                metadata=chunk_metadata,
            )
            chunks.append(chunk)

        # Generate embeddings
        logger.debug("Generating embeddings for chunks...")
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_provider.embed_batch(texts)

        # Store in vector database
        logger.debug("Storing chunks in vector database...")
        self.vector_store.add_chunks(chunks, embeddings)

        logger.info(f"Successfully ingested text with {len(chunks)} chunks")
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        """Delete a document and all its chunks from the knowledge store.

        Args:
            document_id: ID of the document to delete
        """
        logger.info(f"Deleting document: {document_id}")
        self.vector_store.delete_document(document_id)
        logger.info(f"Deleted document: {document_id}")

    def _load_document(self, path: Path) -> str:
        """Load document content from file.

        Args:
            path: Path to the document file

        Returns:
            Document content as string
        """
        suffix = path.suffix.lower()

        if suffix in [".txt", ".md"]:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        elif suffix == ".pdf":
            # TODO: Add PDF support (e.g., using pypdf or pdfplumber)
            raise NotImplementedError("PDF support not yet implemented. Please use .txt or .md files.")
        else:
            # Try to read as text
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
            except Exception as e:
                raise ValueError(f"Unsupported file format: {suffix}. Error: {e}")

