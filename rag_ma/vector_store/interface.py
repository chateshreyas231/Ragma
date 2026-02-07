"""Abstract interface for vector stores."""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from pydantic import BaseModel


class DocumentChunk(BaseModel):
    """Represents a chunk of a document with metadata."""

    content: str
    chunk_id: str
    document_id: str
    chunk_index: int
    metadata: Dict[str, Any] = {}


class VectorStore(ABC):
    """Abstract interface for vector store implementations."""

    @abstractmethod
    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
        """Add document chunks with embeddings to the vector store.

        Args:
            chunks: List of document chunks to add
            embeddings: List of embedding vectors corresponding to chunks
        """
        pass

    @abstractmethod
    def search(
        self, query_embedding: List[float], top_k: int = 5, filters: Optional[Dict] = None
    ) -> List[DocumentChunk]:
        """Search for similar chunks using a query embedding.

        Args:
            query_embedding: Embedding vector for the query
            top_k: Number of top results to return
            filters: Optional metadata filters

        Returns:
            List of relevant document chunks
        """
        pass

    @abstractmethod
    def delete_document(self, document_id: str) -> None:
        """Delete all chunks associated with a document.

        Args:
            document_id: ID of the document to delete
        """
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store.

        Returns:
            Dictionary with statistics (e.g., total chunks, documents)
        """
        pass

