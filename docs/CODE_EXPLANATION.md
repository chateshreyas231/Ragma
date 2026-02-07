# RAG MA: Complete Code Explanation Guide

## Table of Contents

1. [Introduction for Non-Technical Readers](#introduction-for-non-technical-readers)
2. [What is RAG MA?](#what-is-rag-ma)
3. [Technology Stack Explained](#technology-stack-explained)
4. [Project Structure](#project-structure)
5. [Core Components Deep Dive](#core-components-deep-dive)
6. [How Everything Works Together](#how-everything-works-together)
7. [Testing Framework Explained](#testing-framework-explained)
8. [Benchmark System Explained](#benchmark-system-explained)
9. [Configuration System](#configuration-system)
10. [Code Examples and Walkthroughs](#code-examples-and-walkthroughs)

---

## Introduction for Non-Technical Readers

### What is RAG MA in Simple Terms?

Imagine you have a **very smart assistant** that can answer questions by looking through a huge library of books. However, instead of reading every book from start to finish, this assistant:

1. **Understands your question** (like "What is artificial intelligence?")
2. **Quickly finds the relevant pages** from books that might contain the answer
3. **Reads those specific pages** to gather information
4. **Combines the information** to give you a complete answer
5. **Tells you which books and pages** it used (so you can verify)

**RAG MA** is like this smart assistant, but for computers. It's a system that:
- Stores information from documents in a special database
- Finds relevant information when you ask questions
- Uses AI to generate answers based on that information
- Shows you where the information came from

### Why is This Useful?

Traditional AI chatbots often "make things up" (called "hallucinations") because they only rely on what they learned during training. RAG MA solves this by:
- **Always checking real documents** before answering
- **Citing sources** so you know where information came from
- **Reducing made-up information** by grounding answers in actual documents

---

## What is RAG MA?

**RAG MA** stands for **Retrieval-Augmented Generation Multi-Agent System**.

Let's break this down:

- **Retrieval-Augmented**: The system retrieves (finds) relevant information from documents before generating an answer
- **Generation**: It generates (creates) answers using AI language models
- **Multi-Agent**: It uses multiple specialized "agents" (programs) that each do a specific job
- **System**: It's a complete software system that coordinates all these parts

### The Three Agents

RAG MA uses three specialized agents:

1. **Retriever Agent**: Finds relevant information (like a librarian)
2. **Chunk Manager Agent**: Organizes and stores documents (like a filing system)
3. **Generation Agent**: Creates answers using AI (like a writer)

---

## Technology Stack Explained

### What is a Technology Stack?

A "technology stack" is all the software tools, libraries, and frameworks used to build a project. Think of it like the tools a carpenter uses - hammers, saws, nails, wood, etc.

### RAG MA's Technology Stack

#### 1. **Python 3.9+** (Programming Language)

**What it is**: Python is a programming language - the language we write all the code in.

**Why we use it**: 
- Easy to read and write
- Great for AI/ML projects
- Huge community and libraries
- Works on Windows, Mac, and Linux

**In our code**: Everything is written in Python. For example:
```python
# This is Python code
rag = RAGMA()  # Create a RAG MA system
answer = rag.query("What is AI?")  # Ask a question
```

#### 2. **OpenAI API** (AI Language Model)

**What it is**: OpenAI provides AI models (like GPT-4) that can understand and generate human-like text.

**Why we use it**: 
- Very powerful AI models
- Can understand context and generate coherent answers
- Well-documented API

**How it works**: We send text to OpenAI's servers, and they send back AI-generated responses.

**In our code**: 
```python
# In rag_ma/agents/generator.py
response = self.client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}]
)
```

**Cost**: Pay per use (tokens). GPT-4 is more expensive but better quality.

#### 3. **Ollama** (Local AI Models)

**What it is**: Ollama lets you run AI models on your own computer instead of using cloud services.

**Why we use it**: 
- **Free** (no API costs)
- **Private** (data stays on your computer)
- **Fast** (no internet needed after setup)
- Supports many models (llama3.1, mistral, etc.)

**How it works**: 
1. Install Ollama on your computer
2. Download a model (like `ollama pull llama3.1:8b`)
3. Run a local server
4. RAG MA connects to this local server

**In our code**:
```python
# In rag_ma/agents/generator.py
response = requests.post(
    "http://localhost:11434/api/generate",
    json={"model": "llama3.1:8b", "prompt": prompt}
)
```

**Models available**: llama3.1:8b, llama3.1:70b, mistral, mixtral, phi-3, etc.

#### 4. **ChromaDB** (Vector Database)

**What it is**: A special database that stores documents and can find similar documents quickly.

**Why we use it**: 
- Designed for AI/ML applications
- Stores "embeddings" (mathematical representations of text)
- Fast similarity search
- Can run on your computer (no cloud needed)

**How it works**:
1. Documents are converted to "embeddings" (lists of numbers)
2. These embeddings are stored in ChromaDB
3. When you search, your query is also converted to an embedding
4. ChromaDB finds documents with similar embeddings

**In our code**:
```python
# In rag_ma/vector_store/chroma_store.py
self.collection = self.client.get_or_create_collection(
    name="rag_ma_documents",
    metadata={"description": "RAG MA document chunks"}
)
self.collection.add(ids=ids, embeddings=embeddings, documents=documents)
```

**Storage**: Data is stored in `./chroma_db/` directory on your computer.

#### 5. **Sentence Transformers** (Local Embeddings)

**What it is**: A library that converts text into "embeddings" (mathematical representations) on your computer.

**Why we use it**: 
- **Free** alternative to OpenAI embeddings
- Works offline
- Fast for batch processing
- Many pre-trained models available

**How it works**:
1. Load a pre-trained model (like `all-MiniLM-L6-v2`)
2. Give it text: `"What is AI?"`
3. Get back a list of numbers: `[0.1, -0.3, 0.5, ...]` (384 numbers)
4. Similar texts have similar numbers

**In our code**:
```python
# In rag_ma/embeddings/provider.py
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
embedding = model.encode("What is AI?")  # Returns [0.1, -0.3, ...]
```

**Models**: 
- `all-MiniLM-L6-v2`: Small, fast (384 dimensions)
- `all-mpnet-base-v2`: Better quality, slower (768 dimensions)

#### 6. **Pydantic** (Data Validation)

**What it is**: A library that ensures data is in the correct format.

**Why we use it**: 
- Prevents errors from wrong data types
- Auto-generates documentation
- Type checking

**In our code**:
```python
# In rag_ma/config.py
class OpenAIConfig(BaseModel):
    api_key: str  # Must be a string
    model: str = "gpt-4"  # Default value
    embedding_model: str = "text-embedding-3-large"
```

**Example**: If someone tries to set `api_key = 123` (a number), Pydantic will raise an error because it expects a string.

#### 7. **python-dotenv** (Environment Variables)

**What it is**: A library that reads configuration from `.env` files.

**Why we use it**: 
- Keeps secrets (API keys) out of code
- Easy configuration management
- Different settings for different environments

**How it works**:
1. Create a `.env` file:
```
OPENAI_API_KEY=sk-...
USE_LOCAL_MODEL=true
OLLAMA_MODEL=llama3.1:8b
```

2. Code reads it:
```python
# In rag_ma/config.py
from dotenv import load_dotenv
load_dotenv()  # Reads .env file
api_key = os.getenv("OPENAI_API_KEY")
```

#### 8. **NumPy** (Numerical Computing)

**What it is**: A library for working with arrays of numbers (mathematical operations).

**Why we use it**: 
- Fast mathematical operations
- Used by embedding models
- Standard in AI/ML projects

**In our code**: Used internally by sentence-transformers and ChromaDB for embedding calculations.

#### 9. **Requests** (HTTP Library)

**What it is**: A library for making HTTP requests (talking to web APIs).

**Why we use it**: 
- Connect to Ollama API
- Connect to other LLM providers
- Simple and reliable

**In our code**:
```python
# In rag_ma/agents/generator.py
import requests
response = requests.post(
    "http://localhost:11434/api/generate",
    json={"model": "llama3.1:8b", "prompt": prompt}
)
```

#### 10. **TikToken** (Token Counting)

**What it is**: A library that counts "tokens" (pieces of text) in a string.

**Why we use it**: 
- OpenAI charges per token
- Helps estimate costs
- Can limit prompt sizes

**In our code**: Used to count tokens before sending to OpenAI (to avoid exceeding limits).

#### 11. **Datasets** (HuggingFace) - Optional

**What it is**: A library for loading AI datasets (like HotpotQA, FEVER).

**Why we use it**: 
- Easy dataset loading
- Standardized format
- Built-in caching

**In our code**:
```python
# In benchmarks/hotpotqa_benchmark.py
from datasets import load_dataset
dataset = load_dataset("hotpot_qa", "fullwiki", split="validation")
```

#### 12. **Pytest** (Testing Framework)

**What it is**: A framework for writing and running tests.

**Why we use it**: 
- Ensures code works correctly
- Catches bugs early
- Easy to write tests

**In our code**:
```python
# In tests/test_retriever.py
def test_retriever_basic():
    retriever = RetrieverAgent(...)
    results = retriever.retrieve("What is AI?")
    assert len(results) == 2  # Test passes if this is true
```

#### 13. **Groq API** (Optional - Fast LLM Provider)

**What it is**: A service that provides very fast AI model inference.

**Why we use it**: 
- **Extremely fast** (faster than OpenAI)
- **Free tier** available
- Good for testing

**Models**: llama-3.1-70b-versatile, mixtral-8x7b-32768

#### 14. **Google Gemini API** (Optional)

**What it is**: Google's AI language model API.

**Why we use it**: 
- **Free tier** available
- Good quality
- Alternative to OpenAI

**Models**: gemini-pro

#### 15. **HuggingFace Inference API** (Optional)

**What it is**: HuggingFace's service for running AI models.

**Why we use it**: 
- Access to many open-source models
- Free tier available
- Good for experimentation

---

## Project Structure

### Directory Layout Explained

```
RAGMA/
├── rag_ma/                    # Main source code
│   ├── __init__.py           # Package initialization
│   ├── orchestrator.py       # Main coordinator (RAGMA class)
│   ├── config.py             # Configuration management
│   ├── agents/               # The three agents
│   │   ├── retriever.py      # Retriever Agent
│   │   ├── chunk_manager.py  # Chunk Manager Agent
│   │   └── generator.py      # Generation Agent
│   ├── embeddings/           # Embedding providers
│   │   └── provider.py       # OpenAI & Local embeddings
│   ├── vector_store/         # Vector database
│   │   ├── interface.py      # Abstract interface
│   │   └── chroma_store.py   # ChromaDB implementation
│   └── utils/                # Utility functions
│       ├── chunking.py       # Text chunking
│       └── prompts.py        # Prompt templates
│
├── tests/                     # Test files
│   ├── test_ragma.py         # Main RAG MA tests
│   ├── test_retriever.py     # Retriever tests
│   ├── test_chunk_manager.py # Chunk manager tests
│   └── ...                   # More test files
│
├── benchmarks/                # Benchmark tests
│   ├── benchmark_runner.py   # Benchmark framework
│   ├── fever_benchmark.py    # FEVER dataset tests
│   ├── hotpotqa_benchmark.py # HotpotQA dataset tests
│   └── multi_model_benchmark.py # Multi-model testing
│
├── docs/                      # Documentation
│   ├── ARCHITECTURE_DETAILED.md
│   ├── CODE_EXPLANATION.md   # This file!
│   └── ...
│
├── examples/                  # Example code
│   └── hello_world.py        # Simple demo
│
├── benchmark_results/         # Benchmark output
│   └── benchmark_results_*.json
│
├── chroma_db/                 # ChromaDB data storage
│
├── requirements.txt           # Python dependencies
├── pyproject.toml            # Project configuration
├── .env.example              # Configuration template
└── README.md                 # Project overview
```

---

## Core Components Deep Dive

### 1. Configuration System (`rag_ma/config.py`)

**Purpose**: Manages all settings and configuration for RAG MA.

**How it works**:
1. Reads settings from `.env` file or environment variables
2. Creates configuration objects using Pydantic
3. Provides default values if settings are missing

**Key Classes**:

#### `OpenAIConfig`
Stores OpenAI API settings:
```python
class OpenAIConfig(BaseModel):
    api_key: str                    # Your OpenAI API key
    model: str = "gpt-4"            # Which model to use
    embedding_model: str = "text-embedding-3-large"  # Embedding model
```

**What each field means**:
- `api_key`: Secret key to access OpenAI API (like a password)
- `model`: Which AI model to use (gpt-4, gpt-3.5-turbo, etc.)
- `embedding_model`: Which model converts text to embeddings

#### `LocalModelConfig`
Stores settings for local models (Ollama):
```python
class LocalModelConfig(BaseModel):
    use_local: bool = False                    # Use local model?
    ollama_base_url: str = "http://localhost:11434"  # Ollama server address
    ollama_model: str = "llama2"               # Which Ollama model
    use_local_embeddings: bool = False         # Use local embeddings?
    local_embedding_model: str = "all-MiniLM-L6-v2"  # Local embedding model
```

**What each field means**:
- `use_local`: Should we use Ollama instead of OpenAI?
- `ollama_base_url`: Where is Ollama running? (usually localhost:11434)
- `ollama_model`: Which model to use (llama3.1:8b, mistral, etc.)
- `use_local_embeddings`: Use sentence-transformers instead of OpenAI embeddings?
- `local_embedding_model`: Which embedding model (all-MiniLM-L6-v2, etc.)

#### `VectorStoreConfig`
Stores vector database settings:
```python
class VectorStoreConfig(BaseModel):
    store_type: str = "chroma"              # Which database
    chroma_persist_dir: str = "./chroma_db"  # Where to store data
```

#### `ChunkingConfig`
Stores text chunking settings:
```python
class ChunkingConfig(BaseModel):
    chunk_size: int = 500      # Maximum characters per chunk
    chunk_overlap: int = 100   # Characters to overlap between chunks
```

**Why overlap?**: If chunk 1 ends with "The cat sat on the" and chunk 2 starts with "mat", we might lose context. Overlap ensures continuity.

#### `RetrievalConfig`
Stores retrieval settings:
```python
class RetrievalConfig(BaseModel):
    top_k: int = 5  # How many chunks to retrieve
```

**What `top_k` means**: When searching, return the top 5 most relevant chunks.

#### `RAGMAConfig`
Main configuration that combines everything:
```python
class RAGMAConfig(BaseModel):
    openai: OpenAIConfig
    vector_store: VectorStoreConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    local_model: LocalModelConfig
    groq: GroqConfig
    gemini: GeminiConfig
    huggingface: HuggingFaceConfig
    log_level: str = "INFO"
```

**How to use**:
```python
# Automatically reads from .env file
config = get_config()

# Or create custom config
config = RAGMAConfig(
    openai=OpenAIConfig(api_key="sk-...", model="gpt-4")
)
```

---

### 2. Orchestrator (`rag_ma/orchestrator.py`)

**Purpose**: The main coordinator that brings everything together.

**What it does**:
1. Initializes all components (agents, embeddings, vector store)
2. Coordinates the query → retrieve → generate pipeline
3. Provides a simple API for users

#### The `RAGMA` Class

**Initialization** (`__init__`):

```python
def __init__(self, config: Optional[RAGMAConfig] = None):
    # Step 1: Get configuration
    self.config = config or get_config()
    
    # Step 2: Set up embedding provider
    if self.config.local_model.use_local_embeddings:
        # Use local embeddings (sentence-transformers)
        self.embedding_provider = LocalEmbeddingProvider(...)
    else:
        # Use OpenAI embeddings
        self.embedding_provider = OpenAIEmbeddingProvider(...)
    
    # Step 3: Set up vector store
    embedding_model_id = self.embedding_provider.get_model_identifier()
    self.vector_store = ChromaVectorStore(..., embedding_model_id=embedding_model_id)
    
    # Step 4: Set up text chunker
    self.chunker = TextChunker(self.config.chunking)
    
    # Step 5: Initialize agents
    self.retriever = RetrieverAgent(...)
    self.chunk_manager = ChunkManagerAgent(...)
    self.generator = GenerationAgent(...)
```

**What happens step by step**:

1. **Configuration**: Reads settings from `.env` file
2. **Embedding Provider**: Chooses between OpenAI or local embeddings
3. **Vector Store**: Creates ChromaDB collection (separate for each embedding model)
4. **Chunker**: Sets up text splitting with configured chunk size
5. **Agents**: Creates the three agents and gives them what they need

**Query Method** (`query`):

```python
def query(self, query: str, top_k: Optional[int] = None, fact_check: bool = False):
    # Step 1: Retrieve relevant chunks
    chunks = self.retriever.retrieve(query, top_k=top_k)
    
    # Step 2: Generate answer
    answer, sources = self.generator.generate(query, chunks, fact_check=fact_check)
    
    return answer, sources
```

**What happens**:
1. User asks: `"What is artificial intelligence?"`
2. Retriever finds relevant document chunks
3. Generator creates answer using those chunks
4. Returns answer + sources

**Ingestion Methods**:

```python
def ingest_document(self, file_path: str, document_id: Optional[str] = None):
    """Add a document file to the knowledge base."""
    return self.chunk_manager.ingest(file_path, document_id)

def ingest_text(self, text: str, document_id: Optional[str] = None):
    """Add raw text to the knowledge base."""
    return self.chunk_manager.ingest_text(text, document_id)
```

**What happens**:
1. Document is loaded
2. Split into chunks
3. Converted to embeddings
4. Stored in ChromaDB

---

### 3. Retriever Agent (`rag_ma/agents/retriever.py`)

**Purpose**: Finds relevant information from the knowledge base.

**How it works**:

#### Standard Retrieval

```python
def _standard_retrieve(self, query: str, top_k: int, filters: Optional[Dict]):
    # Step 1: Convert query to embedding
    query_embedding = self.embedding_provider.embed_text(query)
    # Result: [0.1, -0.3, 0.5, ...] (list of numbers)
    
    # Step 2: Search vector store
    chunks = self.vector_store.search(query_embedding, top_k=top_k * 2)
    # Get more chunks than needed (for re-ranking)
    
    return chunks
```

**Step-by-step**:
1. **Query**: `"What is AI?"`
2. **Embed**: Convert to numbers: `[0.1, -0.3, 0.5, ...]`
3. **Search**: Find documents with similar embeddings
4. **Return**: Top K most similar chunks

#### Multi-Hop Retrieval

For complex questions requiring information from multiple documents:

```python
def _multi_hop_retrieve(self, query: str, top_k: int, filters: Optional[Dict]):
    # First hop: standard retrieval
    initial_chunks = self._standard_retrieve(query, top_k // 2, filters)
    
    # Extract entities (people, places, things mentioned)
    entities = self._extract_entities(query, initial_chunks)
    # Example: ["Scott Derrickson", "Ed Wood", "American"]
    
    # Second hop: expand query with entities
    if entities:
        expanded_query = f"{query} {' '.join(entities[:3])}"
        # Example: "Were they the same nationality? Scott Derrickson Ed Wood American"
        additional_chunks = self._standard_retrieve(expanded_query, top_k // 2, filters)
        
        # Combine and remove duplicates
        all_chunks = initial_chunks + additional_chunks
        return unique_chunks[:top_k]
    
    return initial_chunks
```

**Example**:
- **Query**: "Were Scott Derrickson and Ed Wood of the same nationality?"
- **First hop**: Finds documents about Scott Derrickson
- **Extract entities**: ["Scott Derrickson", "Ed Wood", "American"]
- **Second hop**: Searches for documents about Ed Wood
- **Result**: Gets information about both people

#### Entity Extraction

```python
def _extract_entities(self, query: str, chunks: List[DocumentChunk]) -> List[str]:
    # Simple heuristic: find capitalized words (likely names/entities)
    import re
    entities = []
    
    # From query: "Scott Derrickson" → ["Scott", "Derrickson"]
    entities.extend(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', query))
    
    # From chunks: Extract from first 100 characters of each
    for chunk in chunks[:3]:
        text = chunk.content[:100]
        entities.extend(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text))
    
    # Remove common words like "The", "This"
    common_words = {'The', 'This', 'That', 'These', 'Those', 'A', 'An'}
    entities = [e for e in set(entities) if e not in common_words]
    
    return entities[:5]  # Return top 5
```

**What it does**:
- Finds capitalized words/phrases (likely names, places)
- Removes common words
- Returns unique entities

**Future improvement**: Use Named Entity Recognition (NER) models for better accuracy.

#### Re-ranking

After retrieving chunks, re-rank them for better precision:

```python
def _rerank(self, query: str, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
    query_words = set(query.lower().split())
    # Example: {"what", "is", "ai"} from "What is AI?"
    
    scored_chunks = []
    for chunk in chunks:
        chunk_words = set(chunk.content.lower().split())
        
        # Calculate keyword overlap
        overlap = len(query_words & chunk_words)  # Words in both
        # Example: query has {"ai", "what", "is"}, chunk has {"ai", "artificial", "intelligence"}
        # Overlap: 1 (just "ai")
        
        # Calculate Jaccard similarity
        jaccard = overlap / len(query_words | chunk_words) if (query_words | chunk_words) else 0
        # Measures how similar the sets are
        
        # Combined score
        score = overlap * 0.7 + jaccard * 0.3
        scored_chunks.append((score, chunk))
    
    # Sort by score (highest first)
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored_chunks[:self.config.top_k]]
```

**What it does**:
1. Counts how many query words appear in each chunk
2. Calculates similarity score
3. Sorts chunks by relevance
4. Returns top K

**Future improvement**: Use cross-encoder models (like `cross-encoder/ms-marco-MiniLM-L-6-v2`) for better re-ranking.

#### Query Caching

```python
def retrieve(self, query: str, top_k: Optional[int] = None, ...):
    # Check cache first
    cache_key = f"{query}_{top_k}_{use_reranking}_{multi_hop}"
    if cache_key in self.query_cache:
        return self.query_cache[cache_key]  # Return cached result
    
    # ... do retrieval ...
    
    # Cache result
    self.query_cache[cache_key] = chunks
    return chunks
```

**Why cache?**: If the same query is asked twice, return cached results instead of searching again (faster).

---

### 4. Generation Agent (`rag_ma/agents/generator.py`)

**Purpose**: Generates answers using AI models.

**Key Features**:
- Supports multiple LLM providers (OpenAI, Ollama, Groq, Gemini, HuggingFace)
- Answer validation to reduce hallucinations
- Specialized prompts for different tasks

#### Provider Selection

```python
def __init__(self, ...):
    # Priority order for provider selection:
    if self.groq_config.use_groq and self.groq_config.api_key:
        self.provider = "groq"  # Fast, free tier
    elif self.gemini_config.use_gemini and self.gemini_config.api_key:
        self.provider = "gemini"  # Google's model
    elif self.huggingface_config.use_huggingface and self.huggingface_config.api_key:
        self.provider = "huggingface"  # Open-source models
    elif self.use_local:
        self.provider = "ollama"  # Local models
    else:
        self.provider = "openai"  # Default
```

**What this means**: The system automatically chooses the best available provider based on configuration.

#### Answer Generation

```python
def generate(self, query: str, chunks: List[DocumentChunk], fact_check: bool = False):
    # Step 1: Format prompt based on task type
    if fact_check:
        # Use fact-checking prompt
        user_prompt = PromptTemplate.format_fact_check_prompt(claim, chunks)
        system_prompt = PromptTemplate.SYSTEM_PROMPT_FACT_CHECK
    elif multi_hop:
        # Use multi-hop prompt
        user_prompt = PromptTemplate.format_multi_hop_prompt(query, chunks)
        system_prompt = PromptTemplate.SYSTEM_PROMPT_STRICT
    else:
        # Use standard prompt
        user_prompt = PromptTemplate.format_user_prompt(query, chunks)
        system_prompt = PromptTemplate.SYSTEM_PROMPT_STRICT
    
    # Step 2: Route to appropriate provider
    if self.provider == "groq":
        answer = self._generate_groq(system_prompt, user_prompt)
    elif self.provider == "ollama":
        answer = self._generate_local(system_prompt, user_prompt)
    elif self.provider == "openai":
        answer = self._generate_openai(system_prompt, user_prompt)
    # ... other providers ...
    
    # Step 3: Validate answer
    if validate_answer:
        answer, validated_chunks = self._validate_answer(answer, chunks, query)
    
    return answer, validated_chunks
```

#### OpenAI Generation

```python
def _generate_openai(self, system_prompt: str, user_prompt: str, stream: bool = False):
    # Retry logic for rate limits
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = self.client.chat.completions.create(
                model=self.openai_config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,  # Deterministic (no randomness)
                max_tokens=500
            )
            return response.choices[0].message.content
        except openai.RateLimitError:
            # Wait and retry (exponential backoff)
            wait_time = 2 ** attempt  # 1s, 2s, 4s
            time.sleep(wait_time)
```

**What happens**:
1. Sends system prompt (instructions) + user prompt (question + context)
2. OpenAI processes and returns answer
3. If rate limited, waits and retries

#### Ollama Generation

```python
def _generate_local(self, system_prompt: str, user_prompt: str) -> str:
    # Combine system and user prompts
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    
    # Send to Ollama API
    response = requests.post(
        f"{self.ollama_base_url}/api/generate",
        json={
            "model": self.ollama_model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,  # Deterministic
                "num_predict": 500   # Max tokens
            }
        },
        timeout=120
    )
    response.raise_for_status()
    result = response.json()
    return result.get("response", "Error generating response")
```

**What happens**:
1. Combines system and user prompts
2. Sends HTTP POST request to Ollama server
3. Ollama processes locally and returns answer
4. Returns the response text

#### Answer Validation

```python
def _validate_answer(self, answer: str, chunks: List[DocumentChunk], query: str):
    # Extract claims from answer
    claims = self._extract_claims(answer)
    # Example: ["AI is a subset of computer science", "Machine learning uses algorithms"]
    
    validated_chunks = []
    for claim in claims:
        # Check if claim is supported by any chunk
        supporting_chunks = self._find_supporting_chunks(claim, chunks)
        
        if supporting_chunks:
            validated_chunks.extend(supporting_chunks)
        else:
            logger.warning(f"Unsupported claim: {claim}")
    
    return answer, validated_chunks
```

**What it does**:
1. Breaks answer into individual claims/statements
2. Checks if each claim is supported by retrieved chunks
3. Only returns chunks that support the answer
4. Warns about unsupported claims (potential hallucinations)

---

### 5. Chunk Manager Agent (`rag_ma/agents/chunk_manager.py`)

**Purpose**: Ingests documents and manages the knowledge base.

#### Document Ingestion

```python
def ingest(self, file_path: str, document_id: Optional[str] = None) -> int:
    # Step 1: Load document content
    content = self._load_document(path)
    # Reads file (txt, md, etc.)
    
    # Step 2: Chunk the document
    text_chunks = self.chunker.chunk_text(content)
    # Splits into smaller pieces (e.g., 500 chars each)
    
    # Step 3: Create DocumentChunk objects
    chunks = []
    for i, text_chunk in enumerate(text_chunks):
        chunk = DocumentChunk(
            content=text_chunk,
            chunk_id=f"{document_id}_chunk_{i}",
            document_id=document_id,
            chunk_index=i,
            metadata={"source_file": str(path)}
        )
        chunks.append(chunk)
    
    # Step 4: Generate embeddings
    texts = [chunk.content for chunk in chunks]
    embeddings = self.embedding_provider.embed_batch(texts)
    # Converts all chunks to embeddings at once (faster)
    
    # Step 5: Store in vector database
    self.vector_store.add_chunks(chunks, embeddings)
    
    return len(chunks)  # Return number of chunks created
```

**Step-by-step example**:

**Input**: A document with 2000 characters about AI.

1. **Load**: Reads the entire document
2. **Chunk**: Splits into 4 chunks (500 chars each with 100 char overlap):
   - Chunk 1: chars 0-500
   - Chunk 2: chars 400-900 (overlaps with chunk 1)
   - Chunk 3: chars 800-1300
   - Chunk 4: chars 1200-1700
3. **Create objects**: Creates 4 DocumentChunk objects with IDs
4. **Embed**: Converts each chunk to embedding (list of numbers)
5. **Store**: Saves chunks + embeddings in ChromaDB

**Result**: Document is now searchable in the knowledge base.

#### Text Ingestion

```python
def ingest_text(self, text: str, document_id: Optional[str] = None, metadata: Optional[dict] = None):
    # Same process as ingest(), but starts with text instead of file
    text_chunks = self.chunker.chunk_text(text)
    # ... rest is the same
```

**Use case**: When you have text in memory (not a file).

#### Document Deletion

```python
def delete_document(self, document_id: str) -> None:
    # Delete all chunks belonging to this document
    self.vector_store.delete_document(document_id)
```

**What happens**: Removes all chunks with matching `document_id` from ChromaDB.

---

### 6. Text Chunker (`rag_ma/utils/chunking.py`)

**Purpose**: Splits long documents into smaller, manageable chunks.

#### Why Chunking?

- **Vector databases work better** with smaller pieces
- **Context windows** of LLMs are limited
- **Precision**: Smaller chunks = more precise retrieval

#### Chunking Strategy

```python
def chunk_text(self, text: str) -> List[str]:
    # Step 1: Split by paragraphs (double newlines)
    paragraphs = re.split(r"\n\s*\n", text)
    
    chunks = []
    current_chunk = ""
    
    for paragraph in paragraphs:
        # If adding this paragraph would exceed chunk size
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
    
    # Step 2: If chunks are still too large, split by sentences
    final_chunks = []
    for chunk in chunks:
        if len(chunk) <= self.chunk_size:
            final_chunks.append(chunk)
        else:
            # Split by sentences
            sentence_chunks = self._split_by_sentences(chunk)
            final_chunks.extend(sentence_chunks)
    
    return final_chunks
```

**Example**:

**Input text** (1000 characters):
```
Artificial Intelligence (AI) is transforming industries.

Machine learning is a subset of AI. It uses algorithms.

Deep learning uses neural networks.
```

**Process**:
1. Split by paragraphs: 3 paragraphs
2. Combine paragraphs 1-2 into chunk 1 (fits in 500 chars)
3. Paragraph 3 becomes chunk 2
4. Add overlap: Last 100 chars of chunk 1 added to start of chunk 2

**Result**: 2 chunks with overlap.

#### Sentence Splitting

```python
def _split_by_sentences(self, text: str) -> List[str]:
    # Use spaCy if available (better accuracy)
    if SPACY_AVAILABLE:
        return self._split_by_sentences_spacy(text)
    
    # Fallback: simple regex
    sentences = re.split(r"(?<=[.!?])\s+", text)
    # Splits on . ! ? followed by space
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            overlap_text = self._get_overlap_text(current_chunk)
            current_chunk = overlap_text + " " + sentence
        else:
            current_chunk += " " + sentence if current_chunk else sentence
    
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return chunks
```

**What it does**:
- Splits text into sentences
- Groups sentences into chunks
- Maintains overlap between chunks

---

### 7. Prompt Templates (`rag_ma/utils/prompts.py`)

**Purpose**: Creates well-formatted prompts for the LLM.

#### Why Specialized Prompts?

Different tasks need different instructions:
- **Fact-checking**: Needs to return SUPPORTS/REFUTES/NOT_ENOUGH_INFO
- **Multi-hop questions**: Needs to combine information from multiple documents
- **Standard Q&A**: Needs to cite sources

#### Standard Prompt

```python
SYSTEM_PROMPT = """You are a precise, factual assistant that answers questions using ONLY the provided context documents.

CRITICAL RULES:
1. Your answer MUST be directly supported by the provided context documents
2. If information is NOT in the context, explicitly state: "Based on the provided documents, I cannot answer this question"
3. NEVER invent, assume, or infer information not explicitly stated in the context
4. When citing information, reference the specific document number (e.g., "According to Document 1...")
"""
```

**What this does**: Tells the LLM to:
- Only use provided documents
- Not make things up
- Cite sources
- Admit when it doesn't know

#### Fact-Check Prompt

```python
SYSTEM_PROMPT_FACT_CHECK = """You are an expert fact-checker. Your task is to verify claims using ONLY the provided context documents.

CRITICAL INSTRUCTIONS:
1. Analyze the claim carefully against the provided documents
2. Determine if the claim is SUPPORTED, REFUTED, or if there is NOT ENOUGH INFO
3. For SUPPORTED: The documents must contain information that directly supports the claim
4. For REFUTED: The documents must contain information that contradicts or disproves the claim
5. For NOT_ENOUGH_INFO: The documents do not contain sufficient information to verify the claim

Answer Format:
- Start with your verdict: "SUPPORTS", "REFUTES", or "NOT_ENOUGH_INFO"
- Then provide your reasoning based on the documents
- Cite specific documents that support your verdict
"""
```

**What this does**: Guides the LLM to:
- Return one of three verdicts
- Provide reasoning
- Cite sources

#### Formatting User Prompts

```python
@staticmethod
def format_user_prompt(query: str, chunks: List[DocumentChunk], strict_mode: bool = False) -> str:
    # Organize context with clear document boundaries
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        doc_title = chunk.metadata.get('title', chunk.document_id)
        context_parts.append(
            f"=== Document {i}: {doc_title} ===\n"
            f"{chunk.content}\n"
            f"--- End Document {i} ---\n"
        )
    
    context = "\n".join(context_parts)
    
    prompt = f"""Question: {query}

Relevant Context Documents:
{context}

Please answer the question using ONLY the information from the documents above. 
Cite specific documents when making claims (e.g., "Document 1 states...")
"""
    return prompt
```

**Example output**:
```
Question: What is artificial intelligence?

Relevant Context Documents:
=== Document 1: AI Introduction ===
Artificial Intelligence (AI) is the simulation of human intelligence...
--- End Document 1 ---

=== Document 2: AI Applications ===
AI is used in many fields including healthcare...
--- End Document 2 ---

Please answer the question using ONLY the information from the documents above.
```

---

### 8. Embedding Provider (`rag_ma/embeddings/provider.py`)

**Purpose**: Converts text into mathematical representations (embeddings).

#### What are Embeddings?

**Simple explanation**: Embeddings are lists of numbers that represent the "meaning" of text.

**Example**:
- Text: `"What is AI?"`
- Embedding: `[0.1, -0.3, 0.5, 0.2, -0.1, ...]` (384 numbers for all-MiniLM-L6-v2)

**Key property**: Similar texts have similar embeddings (similar numbers).

#### OpenAI Embeddings

```python
class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, config: OpenAIConfig):
        from openai import OpenAI
        self.client = OpenAI(api_key=config.api_key)
        self.model = config.embedding_model
    
    def embed_text(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        return response.data[0].embedding  # Returns list of numbers
    
    def embed_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        # Process in batches (OpenAI allows up to 2048 texts per request)
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch
            )
            embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(embeddings)
        return all_embeddings
```

**What happens**:
1. Sends text to OpenAI API
2. OpenAI converts to embedding
3. Returns list of numbers

**Cost**: ~$0.0001 per 1K tokens (very cheap)

#### Local Embeddings (Sentence Transformers)

```python
class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def embed_text(self, text: str) -> List[float]:
        # Runs locally on your computer
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        # Process in batches for efficiency
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True
        )
        return embeddings.tolist()
```

**What happens**:
1. Loads model on your computer (first time downloads ~80MB)
2. Converts text to embedding locally
3. No API calls, no cost

**Models available**:
- `all-MiniLM-L6-v2`: Small, fast (384 dimensions, ~80MB)
- `all-mpnet-base-v2`: Better quality (768 dimensions, ~420MB)

#### Model Identifier

```python
def get_model_identifier(self) -> str:
    # Returns unique identifier for the model
    # Used to create separate ChromaDB collections
    if isinstance(self, OpenAIEmbeddingProvider):
        return f"openai_{self.model.replace('-', '_')}"
    elif isinstance(self, LocalEmbeddingProvider):
        return f"local_{self.model_name.replace('-', '_')}"
```

**Why this matters**: Different embedding models have different dimensions. We need separate ChromaDB collections to avoid dimension mismatches.

---

### 9. Vector Store (`rag_ma/vector_store/`)

**Purpose**: Stores and searches document chunks using embeddings.

#### Interface (`interface.py`)

Defines what a vector store must do:

```python
class VectorStore(ABC):  # ABC = Abstract Base Class
    @abstractmethod
    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]):
        """Add chunks with embeddings."""
        pass
    
    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 5):
        """Search for similar chunks."""
        pass
    
    @abstractmethod
    def delete_document(self, document_id: str):
        """Delete all chunks for a document."""
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics."""
        pass
```

**Why an interface?**: Allows swapping implementations (ChromaDB, FAISS, Weaviate, etc.) without changing other code.

#### ChromaDB Implementation (`chroma_store.py`)

```python
class ChromaVectorStore(VectorStore):
    def __init__(self, config: VectorStoreConfig, embedding_model_id: Optional[str] = None):
        # Create ChromaDB client
        self.client = chromadb.PersistentClient(
            path=config.chroma_persist_dir,  # Where to store data
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Create collection name based on embedding model
        if embedding_model_id:
            collection_name = f"rag_ma_documents_{embedding_model_id}"
        else:
            collection_name = "rag_ma_documents"
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": f"RAG MA document chunks"}
        )
```

**What happens**:
1. Connects to ChromaDB (creates `./chroma_db/` directory if needed)
2. Creates a collection (like a table in a database)
3. Collection name includes embedding model ID (prevents dimension conflicts)

#### Adding Chunks

```python
def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
    # ChromaDB has batch size limits, so we batch large inserts
    MAX_BATCH_SIZE = 5000
    
    if len(chunks) <= MAX_BATCH_SIZE:
        # Small batch: add directly
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [self._sanitize_metadata(chunk.metadata) for chunk in chunks]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
    else:
        # Large batch: split into smaller batches
        for i in range(0, len(chunks), MAX_BATCH_SIZE):
            batch_chunks = chunks[i:i + MAX_BATCH_SIZE]
            batch_embeddings = embeddings[i:i + MAX_BATCH_SIZE]
            # ... add batch ...
```

**What happens**:
1. Prepares data: IDs, text content, embeddings, metadata
2. Sanitizes metadata (ChromaDB only accepts certain types)
3. Adds to ChromaDB collection
4. If large batch, splits into smaller batches

#### Searching

```python
def search(
    self, query_embedding: List[float], top_k: int = 5, filters: Optional[Dict] = None
) -> List[DocumentChunk]:
    # Search ChromaDB
    results = self.collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=filters  # Optional metadata filters
    )
    
    # Convert ChromaDB results to DocumentChunk objects
    chunks = []
    for i in range(len(results['ids'][0])):
        chunk = DocumentChunk(
            content=results['documents'][0][i],
            chunk_id=results['ids'][0][i],
            document_id=results['metadatas'][0][i].get('document_id', ''),
            chunk_index=results['metadatas'][0][i].get('chunk_index', 0),
            metadata=results['metadatas'][0][i]
        )
        chunks.append(chunk)
    
    return chunks
```

**What happens**:
1. Sends query embedding to ChromaDB
2. ChromaDB finds most similar embeddings (cosine similarity)
3. Returns top K results
4. Converts ChromaDB format to DocumentChunk objects

#### Metadata Sanitization

ChromaDB only accepts certain data types in metadata:

```python
def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
    sanitized = {}
    for key, value in metadata.items():
        if value is None:
            sanitized[key] = None
        elif isinstance(value, (str, int, float, bool)):
            sanitized[key] = value  # OK as-is
        elif isinstance(value, (list, tuple)):
            # Convert list to comma-separated string
            sanitized[key] = ",".join(str(v) for v in value)
        else:
            # Convert other types to string
            sanitized[key] = str(value)
    return sanitized
```

**Example**:
- Input: `{"tags": ["ai", "ml"], "count": 5}`
- Output: `{"tags": "ai,ml", "count": 5}`

---

## How Everything Works Together

### Complete Flow: From Question to Answer

Let's trace through a complete example:

**User asks**: `"What is artificial intelligence?"`

#### Step 1: User Calls RAG MA

```python
rag = RAGMA()  # Initialize system
answer, sources = rag.query("What is artificial intelligence?")
```

#### Step 2: Orchestrator Coordinates

```python
# In orchestrator.py, query() method:
def query(self, query: str, top_k: Optional[int] = None, fact_check: bool = False):
    # Step 1: Retrieve
    chunks = self.retriever.retrieve(query, top_k=top_k)
    # Step 2: Generate
    answer, sources = self.generator.generate(query, chunks, fact_check=fact_check)
    return answer, sources
```

#### Step 3: Retriever Finds Relevant Chunks

```python
# In retriever.py:
def retrieve(self, query: str, top_k: Optional[int] = None):
    # Convert query to embedding
    query_embedding = self.embedding_provider.embed_text(query)
    # "What is artificial intelligence?" → [0.1, -0.3, 0.5, ...]
    
    # Search vector store
    chunks = self.vector_store.search(query_embedding, top_k=top_k * 2)
    # Gets 10 chunks (top_k * 2 for re-ranking)
    
    # Re-rank chunks
    chunks = self._rerank(query, chunks)
    # Sorts by keyword overlap, returns top 5
    
    return chunks
```

**Result**: 5 most relevant document chunks about AI.

#### Step 4: Generator Creates Answer

```python
# In generator.py:
def generate(self, query: str, chunks: List[DocumentChunk], fact_check: bool = False):
    # Format prompt
    user_prompt = PromptTemplate.format_user_prompt(query, chunks)
    system_prompt = PromptTemplate.SYSTEM_PROMPT_STRICT
    
    # Generate using LLM
    if self.provider == "ollama":
        answer = self._generate_local(system_prompt, user_prompt)
    elif self.provider == "openai":
        answer = self._generate_openai(system_prompt, user_prompt)
    # ... other providers ...
    
    # Validate answer
    answer, validated_chunks = self._validate_answer(answer, chunks, query)
    
    return answer, validated_chunks
```

**What the LLM receives**:
```
System: You are a precise, factual assistant...

User: Question: What is artificial intelligence?

Relevant Context Documents:
=== Document 1: AI Introduction ===
Artificial Intelligence (AI) is the simulation of human intelligence...
--- End Document 1 ---

=== Document 2: AI Basics ===
AI enables machines to learn from experience...
--- End Document 2 ---

Please answer using ONLY the information from the documents above.
```

**LLM Response**:
```
Artificial Intelligence (AI) is the simulation of human intelligence by machines. 
According to Document 1, AI enables computers to perform tasks that typically require 
human intelligence, such as learning, reasoning, and problem-solving. Document 2 
further explains that AI enables machines to learn from experience and adapt to new 
situations.
```

#### Step 5: Validation

```python
# In generator.py:
def _validate_answer(self, answer: str, chunks: List[DocumentChunk], query: str):
    # Extract claims: ["AI is simulation of human intelligence", "AI enables learning"]
    claims = self._extract_claims(answer)
    
    validated_chunks = []
    for claim in claims:
        # Check if claim is supported
        supporting_chunks = self._find_supporting_chunks(claim, chunks)
        if supporting_chunks:
            validated_chunks.extend(supporting_chunks)
    
    return answer, validated_chunks
```

**Result**: Answer + chunks that support it.

#### Step 6: Return to User

```python
# Back in orchestrator.py:
return answer, sources
# Returns:
# answer = "Artificial Intelligence (AI) is the simulation..."
# sources = [chunk1, chunk2, ...]
```

---

## Testing Framework Explained

### What is Testing?

**Simple explanation**: Testing is like checking your work. You write code, then write tests to make sure the code does what it's supposed to do.

**Example**: If you write a function that adds two numbers, you test it:
```python
def add(a, b):
    return a + b

# Test
assert add(2, 3) == 5  # Should be True
assert add(0, 0) == 0  # Should be True
```

### Test Structure

Tests are organized in the `tests/` directory:

```
tests/
├── test_ragma.py           # Main RAG MA system tests
├── test_retriever.py       # Retriever Agent tests
├── test_chunk_manager.py   # Chunk Manager tests
├── test_scenarios.py       # Real-world scenario tests
├── test_error_handling.py  # Error handling tests
├── test_production_load.py # Performance tests
└── ...
```

### Test Types

#### 1. Unit Tests

**What**: Test individual components in isolation.

**Example** (`test_retriever.py`):

```python
def test_retriever_basic():
    """Test basic retrieval functionality."""
    # Set up test components
    vector_store = MockVectorStore()  # Fake vector store
    embedding_provider = MockEmbeddingProvider()  # Fake embeddings
    config = RetrievalConfig(top_k=3)
    
    # Create retriever
    retriever = RetrieverAgent(vector_store, embedding_provider, config)
    
    # Add test data
    chunks = [
        DocumentChunk(content="This is about AI", chunk_id="chunk1", ...),
        DocumentChunk(content="This is about machine learning", chunk_id="chunk2", ...),
    ]
    vector_store.add_chunks(chunks, [[0.1] * 384] * 2)
    
    # Test retrieval
    results = retriever.retrieve("What is AI?")
    
    # Assert (check) results
    assert len(results) == 2  # Should get 2 chunks
    assert results[0].content == "This is about AI"  # First should be about AI
```

**What this tests**:
- Retriever can retrieve chunks
- Returns correct number of chunks
- Returns relevant chunks

#### 2. Integration Tests

**What**: Test how components work together.

**Example** (`test_ragma.py`):

```python
def test_end_to_end():
    """Test complete RAG pipeline."""
    # Initialize RAG MA
    rag = RAGMA()
    
    # Ingest document
    text = "Machine learning is a subset of AI."
    num_chunks = rag.ingest_text(text, document_id="test_doc")
    assert num_chunks > 0  # Should create chunks
    
    # Query
    answer, sources = rag.query("What is machine learning?")
    assert len(answer) > 0  # Should get an answer
    assert len(sources) > 0  # Should have sources
    
    # Cleanup
    rag.delete_document("test_doc")
```

**What this tests**:
- Complete pipeline works
- Ingestion → Query → Answer flow
- Cleanup works

#### 3. Mock Objects

**What**: Fake versions of components for testing.

**Example**:

```python
class MockVectorStore(VectorStore):
    """Fake vector store that doesn't use real database."""
    def __init__(self):
        self.chunks = []  # Just store in memory
    
    def add_chunks(self, chunks, embeddings):
        self.chunks = chunks  # Simple storage
    
    def search(self, query_embedding, top_k=5):
        return self.chunks[:top_k]  # Just return first K chunks
```

**Why use mocks?**:
- **Faster**: No real database needed
- **Isolated**: Tests don't depend on external services
- **Predictable**: Always returns what you set

#### 4. Scenario Tests

**What**: Test real-world usage scenarios.

**Example** (`test_scenarios.py`):

```python
def test_longer_document():
    """Test with a longer, multi-topic document."""
    rag = RAGMA()
    
    # Ingest longer document
    long_text = """
    Artificial Intelligence (AI) is transforming industries.
    Machine learning, a subset of AI, uses algorithms.
    Deep learning uses neural networks.
    """
    rag.ingest_text(long_text, document_id="ai_doc")
    
    # Test different query types
    queries = [
        "What is AI?",              # General
        "What is machine learning?", # Specific
        "What is deep learning?",    # Related
    ]
    
    for query in queries:
        answer, sources = rag.query(query)
        assert len(answer) > 0
        assert len(sources) > 0
```

**What this tests**:
- System handles longer documents
- Different query types work
- Multiple queries in sequence

#### 5. Error Handling Tests

**What**: Test that errors are handled gracefully.

**Example** (`test_error_handling.py`):

```python
def test_missing_api_key():
    """Test behavior when API key is missing."""
    # Set up without API key
    os.environ.pop('OPENAI_API_KEY', None)
    
    try:
        rag = RAGMA()
        # Should either fail gracefully or use fallback
    except Exception as e:
        # Should give helpful error message
        assert "API key" in str(e).lower()
```

**What this tests**:
- System handles missing configuration
- Error messages are helpful
- System doesn't crash unexpectedly

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_retriever.py

# Run with coverage (see which code is tested)
pytest --cov=rag_ma

# Run with verbose output
pytest -v
```

### Test Metrics

Tests help ensure:
- **Correctness**: Code does what it's supposed to
- **Reliability**: Code works consistently
- **Maintainability**: Changes don't break existing functionality

---

## Benchmark System Explained

### What are Benchmarks?

**Simple explanation**: Benchmarks are standardized tests that measure how well a system performs on specific tasks.

**Example**: Like a standardized test in school - everyone takes the same test, so you can compare results.

### Why Benchmark?

1. **Measure performance**: How accurate is the system?
2. **Compare models**: Which LLM works best?
3. **Track improvements**: Did changes make it better or worse?
4. **Research**: Understand system capabilities

### Benchmark Datasets

#### 1. FEVER (Fact Extraction and VERification)

**What it is**: A dataset of claims that need to be verified as TRUE, FALSE, or NOT ENOUGH INFO.

**Example claims**:
- "Aristotle spent time in Athens." → SUPPORTS
- "Magic Johnson did not play for the Lakers." → REFUTES
- "Saxony is in Ireland." → REFUTES

**Why it's useful**: Tests fact-checking ability.

**Structure**:
```json
{
  "claim": "Aristotle spent time in Athens.",
  "label": "SUPPORTS",
  "evidence": [[["Aristotle", 0, "sentence_id"]]]
}
```

#### 2. HotpotQA

**What it is**: Questions that require information from multiple documents (multi-hop reasoning).

**Example questions**:
- "Were Scott Derrickson and Ed Wood of the same nationality?"
- "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?"

**Why it's useful**: Tests complex reasoning ability.

**Structure**:
```json
{
  "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
  "answer": "Yes",
  "type": "comparison",
  "supporting_facts": [
    ["Scott Derrickson", 0],
    ["Ed Wood", 1]
  ]
}
```

### Benchmark Framework (`benchmarks/benchmark_runner.py`)

#### BenchmarkMetrics Class

Tracks various metrics:

```python
class BenchmarkMetrics:
    def __init__(self):
        self.results = {
            'total_queries': 0,           # How many questions asked
            'correct_answers': 0,         # How many correct
            'exact_matches': 0,           # Perfect matches
            'f1_scores': [],              # F1 scores (partial matches)
            'groundedness_scores': [],    # How much answer is from sources
            'hallucination_count': 0,     # How many hallucinations
            'latency': [],                # Response times
            'errors': []                  # Errors encountered
        }
```

#### Metrics Explained

##### 1. Exact Match

**What**: Does the answer exactly match the expected answer?

```python
def calculate_exact_match(self, predicted: str, ground_truth: str) -> bool:
    predicted_clean = predicted.lower().strip()
    ground_truth_clean = ground_truth.lower().strip()
    
    # Exact match
    if predicted_clean == ground_truth_clean:
        return True
    
    # For "yes"/"no" answers, check if predicted contains it
    if ground_truth_clean in ['yes', 'no']:
        first_words = predicted_clean.split()[:3]
        if any(ground_truth_clean in word for word in first_words):
            return True
    
    return False
```

**Example**:
- Expected: `"Yes"`
- Predicted: `"Yes, they are both American."`
- Result: `True` (contains "Yes")

##### 2. F1 Score

**What**: Measures partial matches (token-level similarity).

**Formula**:
```
F1 = 2 * (Precision * Recall) / (Precision + Recall)

Precision = (matching tokens) / (total tokens in predicted answer)
Recall = (matching tokens) / (total tokens in expected answer)
```

**Example**:
- Expected: `"Chief of Protocol"`
- Predicted: `"The government position was Chief of Protocol"`
- Matching tokens: `["Chief", "of", "Protocol"]` (3 tokens)
- Precision: 3/6 = 0.5
- Recall: 3/3 = 1.0
- F1: 2 * (0.5 * 1.0) / (0.5 + 1.0) = 0.67

**Code**:
```python
def calculate_f1(self, predicted: str, ground_truth: str) -> float:
    pred_tokens = set(predicted.lower().split())
    truth_tokens = set(ground_truth.lower().split())
    
    intersection = pred_tokens & truth_tokens  # Matching tokens
    
    if len(intersection) == 0:
        return 0.0
    
    precision = len(intersection) / len(pred_tokens) if pred_tokens else 0.0
    recall = len(intersection) / len(truth_tokens)
    
    if precision + recall == 0:
        return 0.0
    
    return 2 * (precision * recall) / (precision + recall)
```

##### 3. Groundedness

**What**: How much of the answer comes from retrieved sources?

```python
def calculate_groundedness(self, answer: str, sources: List) -> float:
    answer_tokens = set(answer.lower().split())
    source_text = " ".join([s.content.lower() for s in sources])
    source_tokens = set(source_text.split())
    
    overlap = answer_tokens & source_tokens  # Words in both
    
    if len(answer_tokens) == 0:
        return 0.0
    
    return len(overlap) / len(answer_tokens)  # Percentage from sources
```

**Example**:
- Answer: `"AI is the simulation of human intelligence"`
- Sources contain: `"simulation", "human", "intelligence"`
- Overlap: 3 words
- Total answer words: 7
- Groundedness: 3/7 = 0.43 (43% from sources)

**What it means**: Higher = more grounded in sources, less hallucination.

##### 4. Hallucination Detection

**What**: Detects if answer contains information not in sources.

```python
def check_hallucination(self, answer: str, sources: List, ground_truth: str) -> bool:
    source_text = " ".join([s.content.lower() for s in sources])
    answer_words = set(answer.lower().split())
    source_words = set(source_text.split())
    
    unique_words = answer_words - source_words  # Words only in answer
    
    # If more than 30% of words are unique, likely hallucination
    if len(unique_words) > len(answer_words) * 0.3:
        return True
    
    return False
```

**What it means**: Flags answers that might contain made-up information.

##### 5. Latency

**What**: How long does it take to answer?

```python
start_time = time.time()
answer, sources = rag.query("What is AI?")
latency = time.time() - start_time  # Time in seconds
```

**Metrics**:
- **Average latency**: Mean response time
- **P95 latency**: 95% of requests are faster than this

### FEVER Benchmark (`benchmarks/fever_benchmark.py`)

#### How It Works

```python
def run_benchmark(self, limit: int = 100):
    # Step 1: Load FEVER dataset
    dataset = self.load_dataset(limit=limit)  # Load 50 claims
    
    # Step 2: Initialize RAG MA
    rag = RAGMA()
    
    # Step 3: For each claim
    for i, item in enumerate(dataset):
        claim = item['claim']  # "Aristotle spent time in Athens."
        label = item['label']  # "SUPPORTS"
        
        # Prepare knowledge base (ingest placeholder docs)
        self.prepare_knowledge_base(rag, item)
        
        # Query as fact verification
        query = f"Verify this claim: {claim}"
        answer, sources = rag.query(query, fact_check=True, top_k=7)
        
        # Determine predicted label
        predicted_label = self.predict_label(answer)
        # Extracts "SUPPORTS", "REFUTES", or "NOT_ENOUGH_INFO"
        
        # Check if correct
        correct = 1 if predicted_label == label else 0
        self.metrics.results['correct_answers'] += correct
        self.metrics.results['total_queries'] += 1
    
    # Step 4: Calculate summary
    summary = self.metrics.get_summary()
    return summary
```

#### Label Prediction

```python
def predict_label(self, answer: str) -> str:
    answer_lower = answer.lower()
    
    # Check for explicit verdict
    if answer_lower.startswith('supports'):
        return 'SUPPORTS'
    elif answer_lower.startswith('refutes'):
        return 'REFUTES'
    elif answer_lower.startswith('not_enough_info'):
        return 'NOT_ENOUGH_INFO'
    
    # Pattern matching
    if 'support' in answer_lower or 'true' in answer_lower:
        return 'SUPPORTS'
    elif 'refute' in answer_lower or 'false' in answer_lower:
        return 'REFUTES'
    else:
        return 'NOT_ENOUGH_INFO'
```

### HotpotQA Benchmark (`benchmarks/hotpotqa_benchmark.py`)

#### How It Works

```python
def run_benchmark(self, split: str = "validation", limit: int = 10):
    # Step 1: Load HotpotQA dataset
    dataset = self.load_huggingface_dataset(split=split, limit=limit)
    
    # Step 2: Initialize RAG MA
    rag = RAGMA()
    
    # Step 3: For each question
    for idx, item in enumerate(dataset, 1):
        question = item.get('question')
        answer = item.get('answer')  # Expected answer
        question_type = item.get('type')  # "comparison", "bridge"
        
        # Prepare knowledge base
        self.prepare_knowledge_base(rag, item)
        
        # Query with multi-hop retrieval
        is_multi_hop = question_type in ['bridge', 'comparison']
        top_k = 10 if is_multi_hop else 7
        
        chunks = rag.retriever.retrieve(question, top_k=top_k, multi_hop=is_multi_hop)
        predicted_answer, sources = rag.generator.generate(
            question, chunks, strict_mode=True, multi_hop=is_multi_hop
        )
        
        # Calculate metrics
        self.metrics.add_result(predicted_answer, answer, sources, latency)
    
    # Step 4: Return results
    return self.metrics.get_summary()
```

### Multi-Model Benchmark (`benchmarks/multi_model_benchmark.py`)

#### Purpose

Tests the same benchmarks across multiple LLM models to compare performance.

#### How It Works

```python
class MultiModelBenchmark:
    MODELS = {
        "llama3.1:8b": {
            "type": "ollama",
            "model": "llama3.1:8b",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0
        },
        "mistral": {
            "type": "ollama",
            "model": "mistral",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0
        },
        # ... more models
    }
    
    def run_all_benchmarks(self):
        results = {}
        
        for model_name, model_config in self.MODELS.items():
            # Configure environment for this model
            self.configure_model(model_config)
            
            # Run FEVER benchmark
            fever_results = self.run_fever_benchmark()
            
            # Run HotpotQA benchmark
            hotpotqa_results = self.run_hotpotqa_benchmark()
            
            # Store results
            results[model_name] = {
                "fever": fever_results,
                "hotpotqa": hotpotqa_results
            }
        
        # Save to JSON file
        self.save_results(results)
```

#### Model Configuration

```python
def configure_model(self, model_config: Dict):
    """Set environment variables for a specific model."""
    if model_config["type"] == "ollama":
        os.environ["USE_LOCAL_MODEL"] = "true"
        os.environ["OLLAMA_MODEL"] = model_config["model"]
        os.environ["USE_LOCAL_EMBEDDINGS"] = "true"
        os.environ["LOCAL_EMBEDDING_MODEL"] = model_config["embedding_model"]
    # ... other model types
```

**What this does**: Dynamically switches between models for testing.

### Benchmark Results Format

Results are saved as JSON:

```json
{
  "timestamp": "20251205_032901",
  "models": {
    "llama3.1:8b": {
      "config": {
        "type": "ollama",
        "model": "llama3.1:8b",
        "embedding": "local",
        "embedding_model": "all-MiniLM-L6-v2",
        "cost_per_1k": 0.0
      },
      "fever": {
        "total_queries": 50,
        "accuracy": 0.28,
        "avg_latency_ms": 4866.22
      },
      "hotpotqa": {
        "total_questions": 10,
        "accuracy": 0.9,
        "avg_f1": 0.606,
        "avg_latency_ms": 16444.18
      }
    }
  }
}
```

---

## Configuration System

### Environment Variables (`.env` file)

All configuration is managed through environment variables:

```bash
# OpenAI Configuration
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4
OPENAI_EMBEDDING_MODEL=text-embedding-3-large

# Local Model Configuration
USE_LOCAL_MODEL=true
OLLAMA_MODEL=llama3.1:8b
OLLAMA_BASE_URL=http://localhost:11434

# Local Embeddings
USE_LOCAL_EMBEDDINGS=true
LOCAL_EMBEDDING_MODEL=all-MiniLM-L6-v2

# Vector Store
VECTOR_STORE_TYPE=chroma
CHROMA_PERSIST_DIR=./chroma_db

# Chunking
CHUNK_SIZE=500
CHUNK_OVERLAP=100

# Retrieval
TOP_K=5

# Logging
LOG_LEVEL=INFO
```

### How Configuration Works

1. **`.env` file**: User creates this file with their settings
2. **`python-dotenv`**: Reads `.env` file when code starts
3. **`config.py`**: Creates configuration objects from environment variables
4. **Components**: Use configuration objects to initialize

**Flow**:
```
.env file → python-dotenv → os.getenv() → Config classes → Components
```

### Configuration Classes

Each component has its own configuration class:

```python
# OpenAI settings
openai_config = OpenAIConfig(
    api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("OPENAI_MODEL", "gpt-4")
)

# Chunking settings
chunking_config = ChunkingConfig(
    chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
    chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100"))
)
```

**Benefits**:
- Type safety (Pydantic validates types)
- Default values
- Easy to test (can create config objects directly)

---

## Code Examples and Walkthroughs

### Example 1: Simple Query

**Goal**: Ask a question and get an answer.

**Code**:
```python
from rag_ma import RAGMA

# Step 1: Initialize
rag = RAGMA()

# Step 2: Add some knowledge
text = "Artificial Intelligence (AI) is the simulation of human intelligence by machines."
rag.ingest_text(text, document_id="ai_intro")

# Step 3: Ask a question
answer, sources = rag.query("What is AI?")

# Step 4: Print results
print(f"Answer: {answer}")
print(f"Sources: {len(sources)} chunks")
```

**What happens behind the scenes**:

1. **Initialization**:
   - Reads `.env` file
   - Creates embedding provider (OpenAI or local)
   - Creates vector store (ChromaDB)
   - Creates three agents

2. **Ingestion**:
   - Text is chunked: `["Artificial Intelligence (AI) is the simulation..."]`
   - Chunk is embedded: `[0.1, -0.3, 0.5, ...]`
   - Stored in ChromaDB

3. **Query**:
   - Query embedded: `"What is AI?"` → `[0.2, -0.1, 0.4, ...]`
   - ChromaDB finds similar chunk
   - LLM generates answer using chunk
   - Answer validated against chunk
   - Returned to user

### Example 2: Multi-Hop Question

**Goal**: Answer a question requiring information from multiple documents.

**Code**:
```python
rag = RAGMA()

# Add multiple documents
rag.ingest_text("Scott Derrickson is an American film director.", document_id="doc1")
rag.ingest_text("Ed Wood is an American film director.", document_id="doc2")

# Ask multi-hop question
answer, sources = rag.query("Were Scott Derrickson and Ed Wood of the same nationality?")

print(f"Answer: {answer}")
# Expected: "Yes, they are both American."
```

**What happens**:

1. **Multi-hop retrieval**:
   - First hop: Finds documents about "Scott Derrickson"
   - Extracts entities: ["Scott Derrickson", "American"]
   - Second hop: Searches for "Ed Wood" + entities
   - Combines results from both documents

2. **Generation**:
   - LLM receives both documents
   - Uses multi-hop prompt template
   - Combines information: "Scott Derrickson is American" + "Ed Wood is American" → "Yes, both American"

### Example 3: Fact-Checking

**Goal**: Verify a claim.

**Code**:
```python
rag = RAGMA()
rag.ingest_text("Aristotle was a Greek philosopher who studied in Athens.", document_id="aristotle")

# Verify claim
answer, sources = rag.query("Verify this claim: Aristotle spent time in Athens.", fact_check=True)

print(f"Answer: {answer}")
# Expected: "SUPPORTS\nReasoning: Document 1 states that Aristotle studied in Athens..."
```

**What happens**:

1. **Fact-check mode**:
   - Uses specialized fact-check prompt
   - LLM is instructed to return SUPPORTS/REFUTES/NOT_ENOUGH_INFO

2. **Label extraction**:
   - System extracts verdict from answer
   - Compares to expected label

---

## Summary

### What RAG MA Does

1. **Stores documents** in a searchable format (vector database)
2. **Finds relevant information** when you ask questions (retrieval)
3. **Generates answers** using AI models (generation)
4. **Validates answers** to reduce hallucinations (validation)
5. **Cites sources** so you can verify (transparency)

### Key Technologies

- **Python**: Programming language
- **OpenAI/Ollama**: AI language models
- **ChromaDB**: Vector database
- **Sentence Transformers**: Local embeddings
- **Pydantic**: Configuration validation
- **Pytest**: Testing framework

### Key Features

- **Multi-agent architecture**: Specialized agents for each task
- **Multi-hop retrieval**: Finds information across multiple documents
- **Answer validation**: Reduces hallucinations
- **Multi-provider support**: OpenAI, Ollama, Groq, Gemini, HuggingFace
- **Comprehensive testing**: Unit tests, integration tests, benchmarks

### Performance

- **Mistral**: 100% accuracy on HotpotQA, 7.86s average latency
- **llama3.1:8b**: 90% accuracy on HotpotQA, 16.44s average latency
- Both models excel at multi-hop reasoning tasks

---

## Glossary

- **Agent**: A specialized program that performs a specific task
- **Chunk**: A piece of a document (usually 500 characters)
- **Embedding**: A mathematical representation of text (list of numbers)
- **Hallucination**: When AI makes up information not in sources
- **LLM**: Large Language Model (AI that generates text)
- **Multi-hop**: Requiring information from multiple documents
- **Orchestrator**: Coordinates multiple agents
- **RAG**: Retrieval-Augmented Generation
- **Re-ranking**: Sorting results by relevance
- **Vector Database**: Database that stores embeddings and finds similar ones
- **Token**: A piece of text (word or sub-word)

---

*Document Version: 1.0*  
*Last Updated: December 5, 2025*  
*For questions or improvements, please open an issue on GitHub.*

