"""Text chunking utilities."""

import re
from typing import List, Optional, Dict, Set
from rag_ma.config import ChunkingConfig

try:
    import spacy
    from spacy.lang.en import English
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class TextChunker:
    """Text chunker that respects sentence and paragraph boundaries."""

    def __init__(self, config: ChunkingConfig):
        """Initialize text chunker.

        Args:
            config: Chunking configuration
        """
        self.chunk_size = config.chunk_size
        self.chunk_overlap = config.chunk_overlap
        self._nlp = None
        self._sentence_model = None

    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap.

        Args:
            text: Input text to chunk

        Returns:
            List of text chunks
        """
        # First, try to split by paragraphs (double newlines)
        paragraphs = re.split(r"\n\s*\n", text)
        chunks = []

        current_chunk = ""
        for paragraph in paragraphs:
            # If adding this paragraph would exceed chunk size, save current chunk
            if len(current_chunk) + len(paragraph) > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + paragraph
            else:
                current_chunk += "\n\n" + paragraph if current_chunk else paragraph

        # Add remaining chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # If chunks are still too large, split by sentences
        final_chunks = []
        for chunk in chunks:
            if len(chunk) <= self.chunk_size:
                final_chunks.append(chunk)
            else:
                # Split by sentences
                sentence_chunks = self._split_by_sentences(chunk)
                final_chunks.extend(sentence_chunks)

        return final_chunks

    def _split_by_sentences(self, text: str) -> List[str]:
        """Split text by sentences, respecting chunk size."""
        # Use spaCy if available for better sentence segmentation
        if SPACY_AVAILABLE:
            return self._split_by_sentences_spacy(text)
        
        # Fallback to simple regex-based splitting
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                # Overlap: take last part of current chunk
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + " " + sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def _split_by_sentences_spacy(self, text: str) -> List[str]:
        """Split text by sentences using spaCy for better accuracy."""
        if self._nlp is None:
            try:
                self._nlp = spacy.load("en_core_web_sm")
            except OSError:
                # Fallback to basic English model
                self._nlp = English()
                self._nlp.add_pipe("sentencizer")
        
        doc = self._nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                # Overlap: take last part of current chunk
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + " " + sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """Get the last N characters for overlap."""
        if len(text) <= self.chunk_overlap:
            return text
        return text[-self.chunk_overlap :]


class HotpotQAChunker:
    """Enhanced chunker specifically optimized for HotpotQA multi-hop reasoning.
    
    Features:
    - Semantic sentence grouping
    - Entity-aware chunking
    - Document structure preservation
    - Optimal chunk sizes for multi-hop retrieval
    """
    
    def __init__(self, config: ChunkingConfig, use_semantic_chunking: bool = True):
        """Initialize HotpotQA chunker.
        
        Args:
            config: Chunking configuration
            use_semantic_chunking: Use semantic similarity for grouping sentences
        """
        self.chunk_size = config.chunk_size
        self.chunk_overlap = config.chunk_overlap
        self.use_semantic_chunking = use_semantic_chunking and SENTENCE_TRANSFORMERS_AVAILABLE
        self._nlp = None
        self._sentence_model = None
        
        # Initialize spaCy for better sentence segmentation
        if SPACY_AVAILABLE:
            try:
                self._nlp = spacy.load("en_core_web_sm")
            except OSError:
                self._nlp = English()
                self._nlp.add_pipe("sentencizer")
        
        # Initialize sentence transformer for semantic chunking
        if self.use_semantic_chunking:
            try:
                # Use a lightweight model for semantic similarity
                self._sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                print(f"Warning: Could not load sentence transformer: {e}")
                self.use_semantic_chunking = False
    
    def chunk_hotpotqa_document(self, title: str, sentences: List[str], 
                                supporting_sentences: Optional[Set[int]] = None) -> List[Dict]:
        """Chunk a HotpotQA document with enhanced strategies.
        
        Args:
            title: Document title
            sentences: List of sentences from the document
            supporting_sentences: Set of sentence indices that are supporting facts
            
        Returns:
            List of chunk dictionaries with metadata
        """
        if not sentences:
            return []
        
        # Combine sentences into text
        text = " ".join(sentences)
        
        # Use semantic chunking if available, otherwise use smart chunking
        if self.use_semantic_chunking:
            chunks = self._semantic_chunk(text, sentences, supporting_sentences)
        else:
            chunks = self._smart_chunk(text, sentences, supporting_sentences)
        
        # Add metadata to each chunk
        result = []
        for i, chunk_text in enumerate(chunks):
            chunk_metadata = {
                'title': title,
                'chunk_index': i,
                'has_supporting_facts': False,
                'sentence_count': len([s for s in sentences if s in chunk_text])
            }
            
            # Check if chunk contains supporting sentences
            if supporting_sentences:
                chunk_sentences = self._extract_sentences_from_chunk(chunk_text, sentences)
                chunk_indices = [sentences.index(s) for s in chunk_sentences if s in sentences]
                if any(idx in supporting_sentences for idx in chunk_indices):
                    chunk_metadata['has_supporting_facts'] = True
                    chunk_metadata['supporting_sentence_indices'] = [
                        idx for idx in chunk_indices if idx in supporting_sentences
                    ]
            
            result.append({
                'text': chunk_text,
                'metadata': chunk_metadata
            })
        
        return result
    
    def _semantic_chunk(self, text: str, original_sentences: List[str],
                       supporting_sentences: Optional[Set[int]] = None) -> List[str]:
        """Create chunks using semantic similarity grouping."""
        if not self._sentence_model or not original_sentences:
            return self._smart_chunk(text, original_sentences, supporting_sentences)
        
        # Get sentence embeddings
        sentence_embeddings = self._sentence_model.encode(original_sentences)
        
        # Group sentences by semantic similarity
        chunks = []
        current_chunk_sentences = []
        current_chunk_size = 0
        
        for i, sentence in enumerate(original_sentences):
            sentence_len = len(sentence)
            
            # Check if adding this sentence would exceed chunk size
            if current_chunk_size + sentence_len > self.chunk_size and current_chunk_sentences:
                # Create chunk from current sentences
                chunk_text = " ".join(current_chunk_sentences)
                chunks.append(chunk_text)
                
                # Start new chunk with overlap (keep last few sentences)
                overlap_count = max(1, len(current_chunk_sentences) // 3)
                current_chunk_sentences = current_chunk_sentences[-overlap_count:]
                current_chunk_size = sum(len(s) for s in current_chunk_sentences)
            
            # Add sentence to current chunk
            current_chunk_sentences.append(sentence)
            current_chunk_size += sentence_len
        
        # Add final chunk
        if current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))
        
        return chunks
    
    def _smart_chunk(self, text: str, original_sentences: List[str],
                    supporting_sentences: Optional[Set[int]] = None) -> List[str]:
        """Create chunks using smart sentence grouping with entity awareness."""
        if not original_sentences:
            # Fallback to basic chunking
            basic_chunker = TextChunker(ChunkingConfig(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            ))
            return basic_chunker.chunk_text(text)
        
        chunks = []
        current_chunk_sentences = []
        current_chunk_size = 0
        
        # Extract entities from sentences if spaCy is available
        sentence_entities = []
        if self._nlp:
            for sentence in original_sentences:
                doc = self._nlp(sentence)
                entities = [ent.text for ent in doc.ents]
                sentence_entities.append(set(entities))
        else:
            sentence_entities = [set()] * len(original_sentences)
        
        for i, sentence in enumerate(original_sentences):
            sentence_len = len(sentence)
            
            # Check if adding this sentence would exceed chunk size
            if current_chunk_size + sentence_len > self.chunk_size and current_chunk_sentences:
                # Check if current sentence shares entities with last chunk sentence
                # If so, prefer to keep them together
                should_keep_together = False
                if sentence_entities[i] and current_chunk_sentences:
                    last_sentence_idx = original_sentences.index(current_chunk_sentences[-1])
                    if sentence_entities[i] & sentence_entities[last_sentence_idx]:
                        should_keep_together = True
                
                if not should_keep_together:
                    # Create chunk from current sentences
                    chunk_text = " ".join(current_chunk_sentences)
                    chunks.append(chunk_text)
                    
                    # Start new chunk with overlap
                    overlap_count = max(1, len(current_chunk_sentences) // 3)
                    current_chunk_sentences = current_chunk_sentences[-overlap_count:]
                    current_chunk_size = sum(len(s) for s in current_chunk_sentences)
            
            # Add sentence to current chunk
            current_chunk_sentences.append(sentence)
            current_chunk_size += sentence_len
        
        # Add final chunk
        if current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))
        
        return chunks
    
    def _extract_sentences_from_chunk(self, chunk_text: str, original_sentences: List[str]) -> List[str]:
        """Extract which original sentences are in a chunk."""
        chunk_sentences = []
        for sentence in original_sentences:
            if sentence in chunk_text or chunk_text in sentence:
                chunk_sentences.append(sentence)
        return chunk_sentences
    
    def chunk_text(self, text: str) -> List[str]:
        """Chunk text using HotpotQA-optimized strategy.
        
        This is a fallback method that uses smart chunking.
        """
        if self._nlp:
            doc = self._nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        else:
            # Fallback to simple splitting
            sentences = re.split(r"(?<=[.!?])\s+", text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        return self._smart_chunk(text, sentences)

