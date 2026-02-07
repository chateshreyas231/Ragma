"""Hello World RAG Pipeline Demo

This script demonstrates a basic end-to-end RAG pipeline using RAG MA.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_ma import RAGMA


def main():
    """Run the Hello World RAG demo."""
    print("=" * 60)
    print("RAG MA - Hello World Demo")
    print("=" * 60)
    print()

    # Initialize RAG MA
    print("Initializing RAG MA...")
    rag = RAGMA()
    print("[OK] RAG MA initialized\n")

    # Sample document
    sample_text = """
    RAG MA (Retrieval-Augmented Generation Multi-Agent System) is a modular, 
    open-source middleware for agentic AI. It orchestrates three core autonomous 
    agents: a Retriever Agent for knowledge lookup, a Chunk Management Agent for 
    document ingestion, and a Generation Agent for answer generation.
    
    The system is designed to reduce hallucinations by grounding LLM responses in 
    retrieved documents. Unlike typical prompt-chaining libraries, RAG MA focuses 
    on autonomous agents with a central orchestrator, making it easy to plug in 
    new data sources or reasoning steps.
    
    RAG MA is benchmarked on datasets like HotpotQA, FEVER, and Natural Questions 
    to measure accuracy, groundedness, and hallucination rates. The system supports 
    both OpenAI API and local models via Ollama for flexibility.
    """

    # Ingest the sample document
    print("Ingesting sample document...")
    num_chunks = rag.ingest_text(sample_text, document_id="sample_doc_1")
    print(f"[OK] Document ingested with {num_chunks} chunks\n")

    # Query the system
    queries = [
        "What is RAG MA?",
        "What are the three core agents?",
        "What datasets is RAG MA benchmarked on?",
        "Does RAG MA support local models?",
    ]

    print("Querying the system:")
    print("-" * 60)
    for i, query in enumerate(queries, 1):
        print(f"\nQuery {i}: {query}")
        answer, sources = rag.query(query)
        print(f"Answer: {answer}")
        print(f"Sources: {len(sources)} chunks retrieved")
        if sources:
            print(f"  - First source: {sources[0].content[:100]}...")
        print()

    # Get statistics
    print("-" * 60)
    print("\nKnowledge Store Statistics:")
    stats = rag.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. Please set it in your .env file or environment.")
        print("The demo will fail without it.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != "y":
            sys.exit(1)

    main()

