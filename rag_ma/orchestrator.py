"""RAG MA Orchestrator - Central coordinator for all agents."""

import logging
from typing import Tuple, List, Optional

from rag_ma.agents.retriever import RetrieverAgent
from rag_ma.agents.chunk_manager import ChunkManagerAgent
from rag_ma.agents.generator import GenerationAgent
from rag_ma.vector_store.interface import VectorStore, DocumentChunk
from rag_ma.embeddings.provider import EmbeddingProvider
from rag_ma.utils.chunking import TextChunker
from rag_ma.config import RAGMAConfig, get_config

logger = logging.getLogger(__name__)


class RAGMA:
    """RAG MA Orchestrator - coordinates all agents in the RAG pipeline."""

    def __init__(self, config: Optional[RAGMAConfig] = None):
        """Initialize RAG MA with configuration.

        Args:
            config: RAG MA configuration (uses default if not provided)
        """
        self.config = config or get_config()

        # Set up logging
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )

        # Initialize components
        logger.info("Initializing RAG MA components...")

        # Embedding provider - use local if configured, otherwise OpenAI
        from rag_ma.embeddings.provider import OpenAIEmbeddingProvider, LocalEmbeddingProvider

        if self.config.local_model.use_local_embeddings:
            try:
                self.embedding_provider: EmbeddingProvider = LocalEmbeddingProvider(
                    model_name=self.config.local_model.local_embedding_model
                )
                logger.info(f"Using local embeddings: {self.config.local_model.local_embedding_model}")
            except ImportError as e:
                logger.warning(f"Local embeddings requested but not available: {e}")
                logger.warning("Falling back to OpenAI embeddings. Install with: pip install sentence-transformers")
                self.embedding_provider: EmbeddingProvider = OpenAIEmbeddingProvider(self.config.openai)
            except Exception as e:
                logger.error(f"Error initializing local embeddings: {e}")
                logger.warning("Falling back to OpenAI embeddings")
                self.embedding_provider: EmbeddingProvider = OpenAIEmbeddingProvider(self.config.openai)
        else:
            self.embedding_provider: EmbeddingProvider = OpenAIEmbeddingProvider(self.config.openai)
            logger.info(f"Using OpenAI embeddings: {self.config.openai.embedding_model}")

        # Vector store - pass embedding model identifier to ensure correct collection
        if self.config.vector_store.store_type == "chroma":
            from rag_ma.vector_store.chroma_store import ChromaVectorStore

            embedding_model_id = self.embedding_provider.get_model_identifier()
            self.vector_store: VectorStore = ChromaVectorStore(
                self.config.vector_store,
                embedding_model_id=embedding_model_id
            )
            logger.info(f"Using ChromaDB collection for embedding model: {embedding_model_id}")
        else:
            raise ValueError(f"Unsupported vector store type: {self.config.vector_store.store_type}")

        # Text chunker
        self.chunker = TextChunker(self.config.chunking)

        # Initialize agents
        self.retriever = RetrieverAgent(
            vector_store=self.vector_store,
            embedding_provider=self.embedding_provider,
            config=self.config.retrieval,
        )

        self.chunk_manager = ChunkManagerAgent(
            vector_store=self.vector_store,
            embedding_provider=self.embedding_provider,
            chunker=self.chunker,
        )

        self.generator = GenerationAgent(
            openai_config=self.config.openai,
            local_model_config=self.config.local_model,
            groq_config=self.config.groq,
            gemini_config=self.config.gemini,
            huggingface_config=self.config.huggingface,
        )

        logger.info("RAG MA initialized successfully")

    def query(self, query: str, top_k: Optional[int] = None, fact_check: bool = False) -> Tuple[str, List[DocumentChunk]]:
        """Process a user query through the RAG pipeline.

        Args:
            query: User's question
            top_k: Number of chunks to retrieve (defaults to config value)
            fact_check: Whether this is a fact-checking query (FEVER-style)

        Returns:
            Tuple of (answer, sources) where sources are the document chunks used
        """
        logger.info(f"Processing query: {query[:100]}...")

        # Step 1: Retrieve relevant chunks
        logger.debug("Step 1: Retrieving relevant chunks...")
        chunks = self.retriever.retrieve(query, top_k=top_k)

        # Step 2: Generate answer using retrieved context
        logger.debug("Step 2: Generating answer...")
        answer, sources = self.generator.generate(query, chunks, fact_check=fact_check)

        logger.info("Query processed successfully")
        return answer, sources

    def ingest_document(self, file_path: str, document_id: Optional[str] = None) -> int:
        """Ingest a document into the knowledge store.

        Args:
            file_path: Path to the document file
            document_id: Optional document ID

        Returns:
            Number of chunks created
        """
        return self.chunk_manager.ingest(file_path, document_id)

    def ingest_text(self, text: str, document_id: Optional[str] = None, metadata: Optional[dict] = None) -> int:
        """Ingest raw text into the knowledge store.

        Args:
            text: Raw text content
            document_id: Optional document ID
            metadata: Optional metadata

        Returns:
            Number of chunks created
        """
        return self.chunk_manager.ingest_text(text, document_id, metadata)

    def delete_document(self, document_id: str) -> None:
        """Delete a document from the knowledge store.

        Args:
            document_id: ID of the document to delete
        """
        self.chunk_manager.delete_document(document_id)

    def get_stats(self) -> dict:
        """Get statistics about the knowledge store.

        Returns:
            Dictionary with statistics
        """
        return self.vector_store.get_stats()

