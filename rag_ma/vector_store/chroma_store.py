"""ChromaDB implementation of vector store."""

import chromadb
from typing import List, Optional, Dict, Any
from chromadb.config import Settings

from rag_ma.vector_store.interface import VectorStore, DocumentChunk
from rag_ma.config import VectorStoreConfig


class ChromaVectorStore(VectorStore):
    """ChromaDB-based vector store implementation."""

    def __init__(self, config: VectorStoreConfig, embedding_model_id: Optional[str] = None):
        """Initialize ChromaDB vector store.

        Args:
            config: Vector store configuration
            embedding_model_id: Optional identifier for the embedding model.
                              If provided, collection name will include this to ensure
                              different embedding models use separate collections.
        """
        self.config = config
        self.client = chromadb.PersistentClient(
            path=config.chroma_persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        
        # Create collection name based on embedding model
        if embedding_model_id:
            collection_name = f"rag_ma_documents_{embedding_model_id}"
        else:
            collection_name = "rag_ma_documents"
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": f"RAG MA document chunks (embedding: {embedding_model_id or 'default'})"},
        )

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize metadata for ChromaDB compatibility.
        
        ChromaDB only accepts str, int, float, bool, or None in metadata.
        Converts lists to comma-separated strings and removes unsupported types.
        
        Args:
            metadata: Original metadata dictionary
            
        Returns:
            Sanitized metadata dictionary
        """
        sanitized = {}
        for key, value in metadata.items():
            if value is None:
                sanitized[key] = None
            elif isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif isinstance(value, (list, tuple)):
                # Convert list/tuple to comma-separated string
                # Handle empty lists
                if len(value) == 0:
                    sanitized[key] = ""
                else:
                    sanitized[key] = ",".join(str(v) for v in value)
            elif isinstance(value, set):
                # Convert set to comma-separated string
                if len(value) == 0:
                    sanitized[key] = ""
                else:
                    sanitized[key] = ",".join(str(v) for v in sorted(value))
            else:
                # Convert other types to string
                sanitized[key] = str(value)
        return sanitized

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
        """Add document chunks with embeddings to ChromaDB."""
        # ChromaDB has a batch size limit, so we need to batch large inserts
        MAX_BATCH_SIZE = 5000  # Conservative limit (ChromaDB's limit is ~5461)
        
        if len(chunks) <= MAX_BATCH_SIZE:
            # Small batch, add directly
            ids = [chunk.chunk_id for chunk in chunks]
            documents = [chunk.content for chunk in chunks]
            metadatas = [
                self._sanitize_metadata({
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    **chunk.metadata,
                })
                for chunk in chunks
            ]
            self.collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        else:
            # Large batch, split into smaller batches
            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"Batching {len(chunks)} chunks into ChromaDB (max {MAX_BATCH_SIZE} per batch)")
            
            for i in range(0, len(chunks), MAX_BATCH_SIZE):
                batch_chunks = chunks[i:i + MAX_BATCH_SIZE]
                batch_embeddings = embeddings[i:i + MAX_BATCH_SIZE]
                
                ids = [chunk.chunk_id for chunk in batch_chunks]
                documents = [chunk.content for chunk in batch_chunks]
                metadatas = [
                    self._sanitize_metadata({
                        "document_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        **chunk.metadata,
                    })
                    for chunk in batch_chunks
                ]
                
                self.collection.add(ids=ids, embeddings=batch_embeddings, documents=documents, metadatas=metadatas)
                logger.debug(f"Added batch {i // MAX_BATCH_SIZE + 1} ({len(batch_chunks)} chunks)")

    def search(
        self, query_embedding: List[float], top_k: int = 5, filters: Optional[Dict] = None
    ) -> List[DocumentChunk]:
        """Search for similar chunks in ChromaDB."""
        where = filters if filters else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

        chunks = []
        if results["ids"] and len(results["ids"][0]) > 0:
            for i in range(len(results["ids"][0])):
                chunk = DocumentChunk(
                    content=results["documents"][0][i],
                    chunk_id=results["ids"][0][i],
                    document_id=results["metadatas"][0][i].get("document_id", ""),
                    chunk_index=results["metadatas"][0][i].get("chunk_index", 0),
                    metadata=results["metadatas"][0][i],
                )
                chunks.append(chunk)

        return chunks

    def delete_document(self, document_id: str) -> None:
        """Delete all chunks associated with a document."""
        # ChromaDB doesn't have a direct delete by metadata, so we query first
        all_results = self.collection.get(where={"document_id": document_id})
        if all_results["ids"]:
            self.collection.delete(ids=all_results["ids"])

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the ChromaDB collection."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "store_type": "chromadb",
            "persist_dir": self.config.chroma_persist_dir,
        }

