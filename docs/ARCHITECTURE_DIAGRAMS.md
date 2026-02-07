# RAG MA Architecture Diagrams

This document contains visual representations of the RAG MA architecture using Mermaid diagrams.

## System Overview

```mermaid
graph TB
    subgraph "User Layer"
        User[User/Application]
    end
    
    subgraph "RAG MA Orchestrator"
        Orchestrator[RAG MA<br/>Central Coordinator]
    end
    
    subgraph "Agent Layer"
        Retriever[Retriever Agent<br/>Multi-hop Retrieval<br/>Re-ranking]
        ChunkManager[Chunk Manager Agent<br/>Document Ingestion<br/>Chunking]
        Generator[Generation Agent<br/>Answer Generation<br/>Validation]
    end
    
    subgraph "Infrastructure Layer"
        VectorStore[Vector Store<br/>ChromaDB]
        EmbedProvider[Embedding Provider<br/>OpenAI/Local]
        TextChunker[Text Chunker<br/>Smart Segmentation]
    end
    
    subgraph "LLM Providers"
        OpenAI[OpenAI GPT-4/3.5]
        Ollama[Ollama Local]
        Groq[Groq API]
        Gemini[Google Gemini]
        HuggingFace[HuggingFace API]
    end
    
    User --> Orchestrator
    Orchestrator --> Retriever
    Orchestrator --> ChunkManager
    Orchestrator --> Generator
    
    Retriever --> EmbedProvider
    Retriever --> VectorStore
    
    ChunkManager --> EmbedProvider
    ChunkManager --> TextChunker
    ChunkManager --> VectorStore
    
    Generator --> OpenAI
    Generator --> Ollama
    Generator --> Groq
    Generator --> Gemini
    Generator --> HuggingFace
    
    style Orchestrator fill:#4A90E2,stroke:#2E5C8A,stroke-width:3px,color:#fff
    style Retriever fill:#50C878,stroke:#2E7D4E,stroke-width:2px
    style Generator fill:#FF6B6B,stroke:#C92A2A,stroke-width:2px
    style ChunkManager fill:#FFA500,stroke:#CC7700,stroke-width:2px
```

## Query Processing Flow

```mermaid
sequenceDiagram
    participant User
    participant Orchestrator
    participant Retriever
    participant EmbedProvider
    participant VectorStore
    participant Generator
    participant LLM
    
    User->>Orchestrator: query("What is...?")
    
    Note over Orchestrator: Step 1: Retrieval
    Orchestrator->>Retriever: retrieve(query, top_k=5)
    Retriever->>EmbedProvider: embed_text(query)
    EmbedProvider-->>Retriever: query_embedding
    Retriever->>VectorStore: search(query_embedding, top_k)
    VectorStore-->>Retriever: [chunk1, chunk2, ..., chunk5]
    
    alt Multi-hop Query
        Retriever->>Retriever: extract_entities()
        Retriever->>Retriever: expand_query()
        Retriever->>VectorStore: search(expanded_query)
        VectorStore-->>Retriever: additional_chunks
    end
    
    Retriever->>Retriever: re-rank(chunks)
    Retriever-->>Orchestrator: ranked_chunks
    
    Note over Orchestrator: Step 2: Generation
    Orchestrator->>Generator: generate(query, chunks)
    Generator->>Generator: format_prompt(query, chunks)
    Generator->>LLM: generate_answer(prompt)
    LLM-->>Generator: answer_text
    Generator->>Generator: validate_answer(answer, chunks)
    Generator-->>Orchestrator: (answer, sources)
    Orchestrator-->>User: Final Answer + Sources
```

## Document Ingestion Flow

```mermaid
flowchart TD
    Start[Document Input] --> LoadDoc[Load Document Content]
    LoadDoc --> ChunkText[Text Chunker]
    
    ChunkText --> SplitPara[Split by Paragraphs]
    SplitPara --> SplitSent[Split by Sentences]
    SplitSent --> ApplyOverlap[Apply Overlap]
    
    ApplyOverlap --> CreateChunks[Create DocumentChunk Objects]
    CreateChunks --> GenerateEmbed[Generate Embeddings<br/>Batch Processing]
    
    GenerateEmbed --> SanitizeMeta[Sanitize Metadata<br/>for ChromaDB]
    SanitizeMeta --> StoreChunks[Store in ChromaDB<br/>Collection: rag_ma_documents_{model_id}]
    
    StoreChunks --> ReturnStats[Return Chunk Count]
    
    style Start fill:#4A90E2,color:#fff
    style ReturnStats fill:#50C878,color:#fff
    style GenerateEmbed fill:#FFA500,color:#fff
    style StoreChunks fill:#50C878,color:#fff
```

## Multi-Hop Retrieval Strategy

```mermaid
flowchart TD
    Query[User Query] --> Embed[Embed Query]
    Embed --> FirstHop[First Hop: Standard Retrieval]
    FirstHop --> GetChunks1[Get Top K/2 Chunks]
    
    GetChunks1 --> ExtractEntities[Extract Entities<br/>from Query + Chunks]
    ExtractEntities --> ExpandQuery[Expand Query<br/>with Entities]
    
    ExpandQuery --> SecondHop[Second Hop: Entity-Based Retrieval]
    SecondHop --> GetChunks2[Get Top K/2 Chunks]
    
    GetChunks1 --> Combine[Combine Chunks]
    GetChunks2 --> Combine
    
    Combine --> Deduplicate[Deduplicate by chunk_id]
    Deduplicate --> Rerank[Re-rank by Relevance]
    Rerank --> FinalChunks[Final Top-K Chunks]
    
    style Query fill:#4A90E2,color:#fff
    style FinalChunks fill:#50C878,color:#fff
    style ExtractEntities fill:#FFA500,color:#fff
```

## Answer Generation with Validation

```mermaid
flowchart TD
    Start[Query + Chunks] --> FormatPrompt[Format Prompt<br/>Standard/Multi-hop/Fact-check]
    
    FormatPrompt --> SelectProvider{LLM Provider}
    
    SelectProvider -->|OpenAI| OpenAIGen[OpenAI API]
    SelectProvider -->|Ollama| OllamaGen[Ollama Local]
    SelectProvider -->|Groq| GroqGen[Groq API]
    SelectProvider -->|Gemini| GeminiGen[Gemini API]
    SelectProvider -->|HuggingFace| HFGen[HuggingFace API]
    
    OpenAIGen --> GetAnswer[Get Answer Text]
    OllamaGen --> GetAnswer
    GroqGen --> GetAnswer
    GeminiGen --> GetAnswer
    HFGen --> GetAnswer
    
    GetAnswer --> ExtractClaims[Extract Claims from Answer]
    ExtractClaims --> ValidateClaims[Validate Each Claim]
    
    ValidateClaims --> FindSources[Find Supporting Chunks]
    FindSources --> FilterChunks[Filter Validated Chunks]
    
    FilterChunks --> Return[Return Answer + Sources]
    
    style Start fill:#4A90E2,color:#fff
    style Return fill:#50C878,color:#fff
    style ValidateClaims fill:#FF6B6B,color:#fff
```

## Comparison: RAG vs HyDE vs RAG MA

```mermaid
graph TB
    subgraph "Traditional RAG"
        RAG_Query[Query] --> RAG_Embed[Embed Query]
        RAG_Embed --> RAG_Search[Vector Search]
        RAG_Search --> RAG_Retrieve[Retrieve Top-K]
        RAG_Retrieve --> RAG_LLM[LLM Generation]
    end
    
    subgraph "HyDE"
        HyDE_Query[Query] --> HyDE_Hypo[Generate Hypothetical Answer]
        HyDE_Hypo --> HyDE_Embed[Embed Hypothetical]
        HyDE_Embed --> HyDE_Search[Vector Search]
        HyDE_Search --> HyDE_Retrieve[Retrieve Top-K]
        HyDE_Retrieve --> HyDE_LLM[LLM Generation]
    end
    
    subgraph "RAG MA"
        RAGMA_Query[Query] --> RAGMA_MultiHop[Multi-Hop Retrieval]
        RAGMA_MultiHop --> RAGMA_Entity[Entity Extraction]
        RAGMA_Entity --> RAGMA_Expand[Query Expansion]
        RAGMA_Expand --> RAGMA_Search[Vector Search]
        RAGMA_Search --> RAGMA_Rerank[Re-ranking]
        RAGMA_Rerank --> RAGMA_LLM[Multi-Provider LLM]
        RAGMA_LLM --> RAGMA_Validate[Answer Validation]
        RAGMA_Validate --> RAGMA_Return[Answer + Sources]
    end
    
    style RAG_LLM fill:#FF6B6B
    style HyDE_LLM fill:#FF6B6B
    style RAGMA_LLM fill:#FF6B6B
    style RAGMA_Validate fill:#50C878
```

## Component Dependencies

```mermaid
graph LR
    subgraph "Core Components"
        Orchestrator[RAG MA Orchestrator]
        Config[Configuration Manager]
    end
    
    subgraph "Agents"
        Retriever[Retriever Agent]
        ChunkManager[Chunk Manager Agent]
        Generator[Generation Agent]
    end
    
    subgraph "Utilities"
        EmbedProvider[Embedding Provider]
        VectorStore[Vector Store]
        TextChunker[Text Chunker]
        PromptEngine[Prompt Engine]
    end
    
    subgraph "External Services"
        ChromaDB[(ChromaDB)]
        OpenAI_API[OpenAI API]
        Ollama_API[Ollama API]
        Groq_API[Groq API]
        Gemini_API[Gemini API]
    end
    
    Orchestrator --> Config
    Orchestrator --> Retriever
    Orchestrator --> ChunkManager
    Orchestrator --> Generator
    
    Retriever --> EmbedProvider
    Retriever --> VectorStore
    
    ChunkManager --> EmbedProvider
    ChunkManager --> TextChunker
    ChunkManager --> VectorStore
    
    Generator --> PromptEngine
    Generator --> OpenAI_API
    Generator --> Ollama_API
    Generator --> Groq_API
    Generator --> Gemini_API
    
    VectorStore --> ChromaDB
    EmbedProvider --> OpenAI_API
    
    style Orchestrator fill:#4A90E2,color:#fff
    style Config fill:#9B59B6,color:#fff
```

## Data Structures

```mermaid
classDiagram
    class DocumentChunk {
        +str chunk_id
        +str document_id
        +int chunk_index
        +str content
        +dict metadata
    }
    
    class VectorStore {
        <<interface>>
        +add_chunks(chunks, embeddings)
        +search(embedding, top_k)
        +delete_document(document_id)
        +get_stats()
    }
    
    class EmbeddingProvider {
        <<interface>>
        +embed_text(text) List[float]
        +embed_batch(texts) List[List[float]]
        +get_model_identifier() str
    }
    
    class RAGMA {
        +embedding_provider: EmbeddingProvider
        +vector_store: VectorStore
        +retriever: RetrieverAgent
        +chunk_manager: ChunkManagerAgent
        +generator: GenerationAgent
        +query(query, top_k, fact_check)
        +ingest_document(file_path)
        +ingest_text(text)
    }
    
    class RetrieverAgent {
        +retrieve(query, top_k, multi_hop)
        +_multi_hop_retrieve()
        +_rerank()
        +_extract_entities()
    }
    
    class GenerationAgent {
        +generate(query, chunks, fact_check)
        +_validate_answer()
        +_generate_openai()
        +_generate_local()
    }
    
    class ChunkManagerAgent {
        +ingest(file_path)
        +ingest_text(text)
        +delete_document(document_id)
    }
    
    RAGMA --> RetrieverAgent
    RAGMA --> GenerationAgent
    RAGMA --> ChunkManagerAgent
    RAGMA --> EmbeddingProvider
    RAGMA --> VectorStore
    
    RetrieverAgent --> VectorStore
    RetrieverAgent --> EmbeddingProvider
    
    ChunkManagerAgent --> VectorStore
    ChunkManagerAgent --> EmbeddingProvider
    
    VectorStore --> DocumentChunk
```

## Benchmark Results Visualization

```mermaid
graph TB
    subgraph "Ollama llama3.1:8b"
        L1[FEVER: 28% Accuracy<br/>4.87s Latency]
        L2[HotpotQA: 90% Accuracy<br/>16.44s Latency<br/>F1: 0.606]
    end
    
    subgraph "Ollama Mistral"
        M1[FEVER: 28% Accuracy<br/>4.11s Latency]
        M2[HotpotQA: 100% Accuracy<br/>7.86s Latency<br/>F1: 0.612]
    end
    
    style L2 fill:#50C878,color:#fff
    style M2 fill:#50C878,color:#fff
    style M1 fill:#FFA500
    style L1 fill:#FFA500
```

## Performance Comparison

```mermaid
graph LR
    subgraph "Latency Comparison"
        L1[llama3.1:8b<br/>16.44s]
        M1[Mistral<br/>7.86s]
    end
    
    subgraph "Accuracy Comparison"
        L2[llama3.1:8b<br/>90%]
        M2[Mistral<br/>100%]
    end
    
    style M1 fill:#50C878,color:#fff
    style M2 fill:#50C878,color:#fff
    style L1 fill:#FFA500
    style L2 fill:#FFA500
```

