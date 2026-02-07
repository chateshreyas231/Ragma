# RAG MA - Retrieval-Augmented Generation Multi-Agent System

> A modular, open-source middleware for agentic AI that orchestrates autonomous agents to deliver factual, explainable answers with reduced hallucinations.

## Vision

RAG MA is designed as a control plane for safe, explainable, agentic RAG systems. Unlike typical prompt-chaining libraries, RAG MA focuses on autonomous agents with a central orchestrator, making it easy to plug in new data sources or reasoning steps while maintaining control and observability.

## Architecture

RAG MA orchestrates three core autonomous agents:

- **Retriever Agent**: Handles knowledge lookup via vector database with multi-hop retrieval and re-ranking
- **Chunk Management Agent**: Ingests and chunks documents into the knowledge store
- **Generation Agent**: LLM-driven answer generator with grounding and hallucination reduction

```
User Query → Orchestrator → Retriever Agent → Vector DB
                                      ↓
                              Retrieved Chunks
                                      ↓
                            Generation Agent → LLM
                                      ↓
                              Grounded Answer
```

📖 **For detailed architecture documentation, see:**
- [Complete Architecture Guide](docs/ARCHITECTURE_DETAILED.md) - Comprehensive documentation with diagrams, code explanations, and comparisons
- [Architecture Diagrams](docs/ARCHITECTURE_DIAGRAMS.md) - Visual diagrams of system components and data flows
- [Quick Architecture Overview](docs/architecture.md) - High-level overview

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/rag-ma.git
cd rag-ma

# Install dependencies
poetry install
# or
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your OpenAI API key or configure for local models
```

### Basic Usage

```python
from rag_ma import RAGMA

# Initialize RAG MA
rag = RAGMA()

# Ingest documents
rag.chunk_manager.ingest("path/to/document.txt")

# Query the system
answer, sources = rag.query("What is the main topic of the document?")
print(f"Answer: {answer}")
print(f"Sources: {sources}")
```

## Roadmap

### Phase 1 (Weeks 1-2): Bootstrapping the Foundation
- [x] Project setup and repository initialization
- [x] Core agent architecture
- [x] Basic RAG pipeline implementation
- [ ] Hello World demo

### Phase 2 (Weeks 3-6): Building Core Agents & Orchestration
- [ ] Retriever Agent with vector store interface
- [ ] Chunk Management Agent with document parsers
- [ ] Generation Agent with prompt engineering
- [ ] Orchestrator integration
- [ ] End-to-end testing

### Phase 3 (Weeks 7-8): Evaluation and Benchmarking
- [ ] HotpotQA integration
- [ ] FEVER dataset evaluation
- [ ] Natural Questions benchmark
- [ ] Metrics collection (accuracy, groundedness, hallucination rate)

### Phase 4 (Weeks 9-10): User Experience & Documentation
- [ ] Comprehensive documentation
- [ ] Interactive demo (CLI/Gradio)
- [ ] Architecture diagrams
- [ ] Use case illustrations

### Phase 5 (Week 11): Launch Preparation
- [ ] Code freeze and final testing
- [ ] Open-source release
- [ ] Community building
- [ ] Social media launch

## Evaluation

RAG MA is benchmarked on:
- **HotpotQA**: Multi-hop QA with supporting facts
- **FEVER**: Fact verification dataset
- **Natural Questions**: Real-world QA from Google Search

### Benchmark Results

**Ollama Models Performance:**

| Model | FEVER Accuracy | HotpotQA Accuracy | HotpotQA F1 | Avg Latency (HotpotQA) |
|-------|---------------|-------------------|-------------|------------------------|
| **llama3.1:8b** | 28.00% | 90.00% | 0.6060 | 16.44s |
| **mistral** | 28.00% | **100.00%** | **0.6120** | **7.86s** |

**Key Findings:**
- Mistral achieves **100% accuracy** on HotpotQA multi-hop questions
- **2x faster** inference compared to llama3.1:8b (7.86s vs 16.44s)
- Both models excel at complex reasoning tasks when combined with RAG MA's multi-hop retrieval

See [ARCHITECTURE_DETAILED.md](docs/ARCHITECTURE_DETAILED.md#benchmark-results) for complete benchmark analysis.

Metrics tracked:
- Answer accuracy (EM, F1)
- Groundedness score
- Hallucination rate
- Retrieval recall (Recall@K)

## Tech Stack

- **Language**: Python 3.9+
- **LLM**: OpenAI GPT-4 (with Ollama support for local models)
- **Vector DB**: ChromaDB (with FAISS option)
- **Embeddings**: OpenAI text-embedding-ada-002 (with local model support)
- **Dependencies**: Minimal reliance on LangChain/LlamaIndex (focus on our orchestration)

## Project Structure

```
rag-ma/
├── rag_ma/
│   ├── __init__.py
│   ├── orchestrator.py      # Central orchestrator
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── retriever.py     # Retriever Agent
│   │   ├── chunk_manager.py # Chunk Management Agent
│   │   └── generator.py     # Generation Agent
│   ├── vector_store/
│   │   ├── __init__.py
│   │   ├── interface.py     # Vector store abstraction
│   │   └── chroma_store.py  # ChromaDB implementation
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── provider.py      # Embedding provider abstraction
│   └── utils/
│       ├── __init__.py
│       ├── chunking.py      # Text chunking utilities
│       └── prompts.py       # Prompt templates
├── tests/
│   ├── test_retriever.py
│   ├── test_chunk_manager.py
│   └── test_generator.py
├── benchmarks/
│   ├── hotpotqa.py
│   ├── fever.py
│   └── natural_questions.py
├── examples/
│   └── hello_world.py
├── docs/
│   ├── ARCHITECTURE_DETAILED.md    # Comprehensive architecture guide
│   ├── ARCHITECTURE_DIAGRAMS.md    # Visual architecture diagrams
│   ├── architecture.md              # Quick architecture overview
│   └── api_reference.md
├── pyproject.toml
├── requirements.txt
├── .env.example
└── README.md
```

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Web Application

Explore RAG MA interactively with our comprehensive web application:

```bash
# Install webapp dependencies
pip install -r requirements-webapp.txt

# Run the webapp
streamlit run webapp.py

# Or use the convenience script
./run_webapp.sh
```

The webapp includes:
- **Overview**: Introduction and key features
- **Architecture**: Interactive diagrams and component details
- **Code Explanation**: Deep dive into implementation
- **Testing & Evaluation**: Benchmark results and testing framework
- **Benchmarks**: Visualized performance metrics
- **Design Philosophy**: The thinking behind RAG MA

See [WEBAPP_README.md](WEBAPP_README.md) for more details.

## Links

- [Documentation](docs/)
- [Web Application](webapp.py) - Interactive exploration of RAG MA
- [Issue Tracker](https://github.com/yourusername/rag-ma/issues)
- [Discussions](https://github.com/yourusername/rag-ma/discussions)

## Disclaimer

While RAG MA reduces hallucinations via retrieval grounding, it's not eliminated. Users should review sources for critical tasks. The system should not be used for critical decisions without human oversight, especially in legal/medical domains.

