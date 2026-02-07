# API Reference

## RAGMA (Orchestrator)

The main entry point for RAG MA.

### Methods

#### `__init__(config: Optional[RAGMAConfig] = None)`

Initialize RAG MA with configuration.

**Parameters:**
- `config`: Optional configuration object (uses defaults from environment if not provided)

**Example:**
```python
from rag_ma import RAGMA

rag = RAGMA()
```

#### `query(query: str, top_k: Optional[int] = None) -> Tuple[str, List[DocumentChunk]]`

Process a user query through the RAG pipeline.

**Parameters:**
- `query`: User's question
- `top_k`: Number of chunks to retrieve (defaults to config value)

**Returns:**
- Tuple of `(answer, sources)` where sources are the document chunks used

**Example:**
```python
answer, sources = rag.query("What is machine learning?")
```

#### `ingest_document(file_path: str, document_id: Optional[str] = None) -> int`

Ingest a document file into the knowledge store.

**Parameters:**
- `file_path`: Path to the document file (.txt, .md supported)
- `document_id`: Optional document ID (generated if not provided)

**Returns:**
- Number of chunks created

**Example:**
```python
num_chunks = rag.ingest_document("document.txt")
```

#### `ingest_text(text: str, document_id: Optional[str] = None, metadata: Optional[dict] = None) -> int`

Ingest raw text into the knowledge store.

**Parameters:**
- `text`: Raw text content
- `document_id`: Optional document ID
- `metadata`: Optional metadata to attach to chunks

**Returns:**
- Number of chunks created

**Example:**
```python
num_chunks = rag.ingest_text("Some text content...", metadata={"source": "web"})
```

#### `delete_document(document_id: str) -> None`

Delete a document from the knowledge store.

**Parameters:**
- `document_id`: ID of the document to delete

**Example:**
```python
rag.delete_document("doc123")
```

#### `get_stats() -> dict`

Get statistics about the knowledge store.

**Returns:**
- Dictionary with statistics (total_chunks, store_type, etc.)

**Example:**
```python
stats = rag.get_stats()
print(f"Total chunks: {stats['total_chunks']}")
```

## RetrieverAgent

Agent responsible for retrieving relevant knowledge.

### Methods

#### `retrieve(query: str, top_k: Optional[int] = None, filters: Optional[Dict] = None) -> List[DocumentChunk]`

Retrieve relevant document chunks for a query.

**Parameters:**
- `query`: User query string
- `top_k`: Number of top results
- `filters`: Optional metadata filters

**Returns:**
- List of relevant document chunks

## ChunkManagerAgent

Agent responsible for document ingestion and management.

### Methods

#### `ingest(file_path: str, document_id: Optional[str] = None) -> int`

Ingest a document file.

#### `ingest_text(text: str, document_id: Optional[str] = None, metadata: Optional[dict] = None) -> int`

Ingest raw text.

#### `delete_document(document_id: str) -> None`

Delete a document and all its chunks.

## GenerationAgent

Agent responsible for generating answers using LLM.

### Methods

#### `generate(query: str, chunks: List[DocumentChunk], stream: bool = False) -> Tuple[str, List[DocumentChunk]]`

Generate an answer using retrieved context.

**Parameters:**
- `query`: User query
- `chunks`: Retrieved document chunks
- `stream`: Whether to stream the response

**Returns:**
- Tuple of `(answer, sources)`

## DocumentChunk

Represents a chunk of a document.

### Attributes

- `content`: Text content of the chunk
- `chunk_id`: Unique identifier for the chunk
- `document_id`: ID of the parent document
- `chunk_index`: Index of the chunk within the document
- `metadata`: Additional metadata dictionary

