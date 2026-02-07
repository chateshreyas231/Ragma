"""Enhanced Retriever Agent with re-ranking and multi-hop support."""

import logging
from typing import List, Optional, Dict, Tuple
import numpy as np

from rag_ma.vector_store.interface import VectorStore, DocumentChunk
from rag_ma.embeddings.provider import EmbeddingProvider
from rag_ma.config import RetrievalConfig

logger = logging.getLogger(__name__)


class RetrieverAgent:
    """Enhanced Retriever Agent with advanced retrieval strategies."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        config: RetrievalConfig,
    ):
        """Initialize Enhanced Retriever Agent."""
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.config = config
        self.query_cache: Dict[str, List[DocumentChunk]] = {}

    def retrieve(
        self, 
        query: str, 
        top_k: Optional[int] = None, 
        filters: Optional[Dict] = None,
        use_reranking: bool = True,
        multi_hop: bool = False
    ) -> List[DocumentChunk]:
        """Enhanced retrieval with optional re-ranking and multi-hop support.
        
        Args:
            query: User query string
            top_k: Number of top results
            filters: Optional metadata filters
            use_reranking: Whether to use cross-encoder re-ranking
            multi_hop: Whether to use multi-hop retrieval strategy
            
        Returns:
            List of relevant document chunks
        """
        top_k = top_k or self.config.top_k
        
        # Check cache
        cache_key = f"{query}_{top_k}_{use_reranking}_{multi_hop}"
        if cache_key in self.query_cache:
            logger.debug(f"Cache hit for query: {query}")
            return self.query_cache[cache_key]
        
        if multi_hop:
            chunks = self._multi_hop_retrieve(query, top_k, filters)
        else:
            chunks = self._standard_retrieve(query, top_k, filters)
        
        # Re-ranking for better precision
        if use_reranking and len(chunks) > 1:
            chunks = self._rerank(query, chunks)
        
        # Cache results
        self.query_cache[cache_key] = chunks
        
        logger.info(f"Retrieved {len(chunks)} chunks for query: {query[:50]}...")
        return chunks

    def _standard_retrieve(self, query: str, top_k: int, filters: Optional[Dict]) -> List[DocumentChunk]:
        """Standard vector similarity retrieval."""
        query_embedding = self.embedding_provider.embed_text(query)
        chunks = self.vector_store.search(query_embedding, top_k=top_k * 2, filters=filters)  # Get more for re-ranking
        return chunks

    def _multi_hop_retrieve(self, query: str, top_k: int, filters: Optional[Dict]) -> List[DocumentChunk]:
        """Multi-hop retrieval strategy for complex questions.
        
        Strategy:
        1. Initial retrieval with the full question
        2. Extract entities/mentions from initial results
        3. Expand query with related entities
        4. Retrieve additional relevant documents
        """
        # First hop: standard retrieval
        initial_chunks = self._standard_retrieve(query, top_k // 2, filters)
        
        # Extract potential entities/mentions from initial results
        # (Simplified - you can use NER or LLM for better extraction)
        entities = self._extract_entities(query, initial_chunks)
        
        # Second hop: retrieve documents mentioning entities
        if entities:
            expanded_query = f"{query} {' '.join(entities[:3])}"  # Add top entities
            additional_chunks = self._standard_retrieve(expanded_query, top_k // 2, filters)
            
            # Combine and deduplicate
            all_chunks = initial_chunks + additional_chunks
            seen_ids = set()
            unique_chunks = []
            for chunk in all_chunks:
                if chunk.chunk_id not in seen_ids:
                    seen_ids.add(chunk.chunk_id)
                    unique_chunks.append(chunk)
            
            return unique_chunks[:top_k]
        
        return initial_chunks

    def _extract_entities(self, query: str, chunks: List[DocumentChunk]) -> List[str]:
        """Extract potential entities from query and chunks.
        
        This is a simplified version. For better results, use:
        - Named Entity Recognition (spaCy, NLTK)
        - LLM-based entity extraction
        - Coreference resolution
        """
        # Simple heuristic: extract capitalized words and phrases
        import re
        entities = []
        
        # From query
        entities.extend(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', query))
        
        # From chunks (first 100 chars of each)
        for chunk in chunks[:3]:
            text = chunk.content[:100]
            entities.extend(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text))
        
        # Remove duplicates and common words
        common_words = {'The', 'This', 'That', 'These', 'Those', 'A', 'An'}
        entities = [e for e in set(entities) if e not in common_words]
        
        return entities[:5]  # Return top 5

    def _rerank(self, query: str, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Re-rank chunks using cross-encoder or keyword matching.
        
        For production, use a cross-encoder model like:
        - sentence-transformers cross-encoder
        - BM25 for keyword matching
        
        Here we use a simple keyword-based re-ranking.
        """
        query_words = set(query.lower().split())
        
        scored_chunks = []
        for chunk in chunks:
            chunk_words = set(chunk.content.lower().split())
            
            # Calculate keyword overlap score
            overlap = len(query_words & chunk_words)
            jaccard = overlap / len(query_words | chunk_words) if (query_words | chunk_words) else 0
            
            # Combined score (you can weight these differently)
            score = overlap * 0.7 + jaccard * 0.3
            scored_chunks.append((score, chunk))
        
        # Sort by score and return top_k
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored_chunks[:self.config.top_k]]

    def clear_cache(self) -> None:
        """Clear the query cache."""
        self.query_cache.clear()
        logger.debug("Query cache cleared")

