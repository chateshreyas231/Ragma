# test_scenarios.py
from rag_ma import RAGMA

def test_longer_document():
    """Test with a longer, multi-topic document."""
    rag = RAGMA()
    
    # Ingest a longer document with multiple topics
    long_text = """
    Artificial Intelligence (AI) is transforming industries across the globe.
    Machine learning, a subset of AI, uses algorithms to find patterns in data.
    Deep learning uses neural networks with multiple layers to process information.
    Natural language processing enables computers to understand human language.
    Computer vision allows machines to interpret visual information from images.
    Reinforcement learning trains agents through rewards and penalties.
    """
    
    print("Ingesting longer document...")
    num_chunks = rag.ingest_text(long_text, document_id="ai_doc")
    print(f"Created {num_chunks} chunks\n")
    
    # Test retrieval with different types of queries
    queries = [
        "What is AI?",                    # General question
        "What is machine learning?",      # Specific topic
        "What is deep learning?",         # Related topic
        "What is NLP?",                   # Acronym query
        "How do neural networks work?",   # How question
    ]
    
    print("Testing different query types:")
    print("=" * 60)
    for query in queries:
        answer, sources = rag.query(query)
        print(f"\nQuery: {query}")
        print(f"Answer: {answer[:150]}...")  # First 150 chars
        print(f"Sources: {len(sources)} chunks retrieved")
        if sources:
            print(f"  - First chunk preview: {sources[0].content[:80]}...")
    
    # Cleanup
    rag.delete_document("ai_doc")
    print("\n" + "=" * 60)
    print("Test completed!")

if __name__ == "__main__":
    test_longer_document()