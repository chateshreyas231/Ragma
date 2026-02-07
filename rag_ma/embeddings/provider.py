"""Embedding provider implementations."""

from abc import ABC, abstractmethod
from typing import List
from openai import OpenAI
import logging

from rag_ma.config import OpenAIConfig

logger = logging.getLogger(__name__)

# Check if sentence-transformers is available
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# OpenAI embedding API limits
MAX_TOKENS_PER_REQUEST = 300000  # Maximum tokens per embedding request
MAX_ITEMS_PER_REQUEST = 2048  # Maximum number of items per request (safety limit)
# Rough estimate: 1 token ≈ 4 characters for English text
# Using a conservative estimate of 3.5 chars per token to leave safety margin
CHARS_PER_TOKEN = 3.5
MAX_CHARS_PER_REQUEST = int(MAX_TOKENS_PER_REQUEST * CHARS_PER_TOKEN)


class EmbeddingProvider(ABC):
    """Abstract interface for embedding providers."""

    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            Embedding vector as a list of floats
        """
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        pass
    
    def get_model_identifier(self) -> str:
        """Get a unique identifier for the embedding model.
        
        This is used to create separate vector store collections for different models.
        
        Returns:
            String identifier for the embedding model
        """
        # Default implementation - subclasses should override
        return "default"


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embedding provider implementation."""

    def __init__(self, config: OpenAIConfig):
        """Initialize OpenAI embedding provider.

        Args:
            config: OpenAI configuration
        """
        self.config = config
        self.client = OpenAI(api_key=config.api_key)
    
    def get_model_identifier(self) -> str:
        """Get OpenAI embedding model identifier."""
        # Sanitize model name for use in collection name (replace special chars)
        return f"openai_{self.config.embedding_model.replace('-', '_').replace('.', '_')}"

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding using OpenAI API."""
        response = self.client.embeddings.create(model=self.config.embedding_model, input=text)
        return response.data[0].embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts.
        
        Automatically batches large requests to respect OpenAI's token limits.
        """
        if not texts:
            return []
        
        # Filter out empty texts (they cause API errors)
        valid_texts = [(i, text) for i, text in enumerate(texts) if text and text.strip()]
        if not valid_texts:
            logger.warning("All texts are empty, returning empty embeddings")
            return [[] for _ in texts]
        
        # Check if we need to batch
        total_chars = sum(len(text) for _, text in valid_texts)
        
        if total_chars <= MAX_CHARS_PER_REQUEST:
            # Single batch is fine
            batch_texts = [text for _, text in valid_texts]
            response = self.client.embeddings.create(
                model=self.config.embedding_model, 
                input=batch_texts
            )
            # Map back to original positions (empty texts get empty embeddings)
            embeddings_dict = {i: item.embedding for i, item in zip([idx for idx, _ in valid_texts], response.data)}
            return [embeddings_dict.get(i, []) for i in range(len(texts))]
        
        # Need to batch - split into chunks that respect the limit
        logger.info(f"Batching {len(texts)} texts ({total_chars:,} chars) into multiple requests")
        all_embeddings = {}
        current_batch = []
        current_batch_indices = []
        current_batch_chars = 0
        
        for idx, text in valid_texts:
            text_chars = len(text)
            
            # Warn if a single text is very large (might still work but inefficient)
            if text_chars > MAX_CHARS_PER_REQUEST:
                logger.warning(f"Text at index {idx} is {text_chars:,} chars, exceeding limit of {MAX_CHARS_PER_REQUEST:,}. Will attempt anyway.")
            
            # Check if adding this text would exceed the limit (chars or item count)
            would_exceed_chars = current_batch_chars + text_chars > MAX_CHARS_PER_REQUEST
            would_exceed_items = len(current_batch) >= MAX_ITEMS_PER_REQUEST
            
            if (would_exceed_chars or would_exceed_items) and len(current_batch) > 0:
                # Process current batch (ensure it's not empty and valid)
                if not current_batch:
                    logger.error("Attempted to process empty batch, skipping")
                    continue
                
                # Validate batch before sending
                if not all(isinstance(t, str) for t in current_batch):
                    logger.error(f"Batch contains non-string values: {[type(t).__name__ for t in current_batch]}")
                    raise ValueError("Batch must contain only strings")
                
                logger.debug(f"Processing batch of {len(current_batch)} texts ({current_batch_chars:,} chars)")
                try:
                    response = self.client.embeddings.create(
                        model=self.config.embedding_model,
                        input=current_batch
                    )
                    # Store embeddings with their original indices
                    for orig_idx, embedding in zip(current_batch_indices, response.data):
                        all_embeddings[orig_idx] = embedding.embedding
                except Exception as e:
                    logger.error(f"Error processing batch of {len(current_batch)} texts: {e}")
                    logger.error(f"Batch sizes: {[len(t) for t in current_batch[:5]]}...")  # Show first 5
                    raise
                
                # Start new batch
                current_batch = [text]
                current_batch_indices = [idx]
                current_batch_chars = text_chars
            else:
                # Add to current batch
                current_batch.append(text)
                current_batch_indices.append(idx)
                current_batch_chars += text_chars
        
        # Process remaining batch
        if current_batch and len(current_batch) > 0:
            # Validate batch before sending
            if not all(isinstance(t, str) for t in current_batch):
                logger.error(f"Final batch contains non-string values: {[type(t).__name__ for t in current_batch]}")
                raise ValueError("Batch must contain only strings")
            
            logger.debug(f"Processing final batch of {len(current_batch)} texts ({current_batch_chars:,} chars)")
            try:
                response = self.client.embeddings.create(
                    model=self.config.embedding_model,
                    input=current_batch
                )
                # Store embeddings with their original indices
                for orig_idx, embedding in zip(current_batch_indices, response.data):
                    all_embeddings[orig_idx] = embedding.embedding
            except Exception as e:
                logger.error(f"Error processing final batch of {len(current_batch)} texts: {e}")
                logger.error(f"Batch sizes: {[len(t) for t in current_batch[:5]]}...")  # Show first 5
                raise
        
        # Map back to original positions (empty texts get empty embeddings)
        result = [all_embeddings.get(i, []) for i in range(len(texts))]
        logger.info(f"Generated {len([e for e in result if e])} embeddings from {len(texts)} texts")
        return result


class LocalEmbeddingProvider(EmbeddingProvider):
    """Local embedding provider using sentence-transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize local embedding provider.
        
        Args:
            model_name: Name of the sentence-transformers model
                       Options: 
                       - "all-MiniLM-L6-v2" (fast, 384 dims, ~80MB) - Recommended for most use cases
                       - "all-mpnet-base-v2" (slower, better quality, 768 dims, ~420MB)
                       - "all-MiniLM-L12-v2" (balanced, 384 dims, ~120MB)
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. Install with: pip install sentence-transformers"
            )
        
        logger.info(f"Loading local embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        logger.info(f"Local embedding model '{model_name}' loaded successfully")
    
    def get_model_identifier(self) -> str:
        """Get local embedding model identifier."""
        # Sanitize model name for use in collection name (replace special chars)
        return f"local_{self.model_name.replace('-', '_').replace('/', '_')}"
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding using local model."""
        if not text or not text.strip():
            logger.warning("Empty text provided, returning empty embedding")
            return []
        
        embedding = self.model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        return embedding.tolist()
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        if not texts:
            return []
        
        # Filter out empty texts
        valid_texts = [(i, text) for i, text in enumerate(texts) if text and text.strip()]
        if not valid_texts:
            logger.warning("All texts are empty, returning empty embeddings")
            return [[] for _ in texts]
        
        batch_texts = [text for _, text in valid_texts]
        embeddings = self.model.encode(
            batch_texts, 
            convert_to_numpy=True, 
            show_progress_bar=len(batch_texts) > 100  # Only show progress for large batches
        )
        
        # Map back to original positions
        embeddings_dict = {i: emb.tolist() for i, emb in zip([idx for idx, _ in valid_texts], embeddings)}
        result = [embeddings_dict.get(i, []) for i in range(len(texts))]
        
        logger.debug(f"Generated {len([e for e in result if e])} embeddings from {len(texts)} texts")
        return result

