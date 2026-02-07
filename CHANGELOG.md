# Changelog

All notable changes to RAG MA will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-XX-XX

### Added
- Initial MVP release
- Core orchestrator (`RAGMA`) for coordinating agents
- Retriever Agent with vector store interface
- Chunk Management Agent for document ingestion
- Generation Agent with OpenAI and Ollama support
- ChromaDB vector store implementation
- OpenAI embedding provider
- Text chunking utilities with overlap support
- Prompt templates for grounded generation
- Configuration management via environment variables
- Hello World demo script
- Unit tests for core components
- Comprehensive documentation (README, architecture, API reference, quickstart)
- MIT License
- Contributing guidelines

### Features
- End-to-end RAG pipeline: query → retrieve → generate
- Document ingestion (text, markdown)
- Semantic search via vector embeddings
- Grounded answer generation with source citations
- Query caching for performance
- Modular architecture for extensibility
- Support for both OpenAI API and local models (Ollama)

### Known Limitations
- PDF support not yet implemented
- Single-turn queries only (no multi-turn conversation)
- No multi-hop reasoning agent yet
- Basic chunking strategy (can be improved)
- No web search integration yet

## [Unreleased]

### Planned
- Multi-hop reasoning agent
- Web search integration
- PDF document support
- Advanced re-ranking
- Streaming responses
- Benchmark evaluation scripts (HotpotQA, FEVER, NQ)
- Interactive demo UI (Gradio/Streamlit)
- Performance optimizations

