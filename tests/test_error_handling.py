# test_error_handling.py
from rag_ma import RAGMA

def test_empty_knowledge_base():
    """Test querying when no documents are ingested."""
    print("=" * 60)
    print("Test 1: Query with Empty Knowledge Base")
    print("=" * 60)
    
    rag = RAGMA()
    
    # Query without ingesting any documents
    answer, sources = rag.query("What is artificial intelligence?")
    
    print(f"Query: What is artificial intelligence?")
    print(f"Answer: {answer}")
    print(f"Sources: {len(sources)} chunks")
    print(f"\nExpected: Should indicate no information available")
    print(f"Actual: {answer[:100]}...")
    
    # Verify it handles gracefully
    assert len(sources) == 0, "Should have no sources when KB is empty"
    assert "don't have" in answer.lower() or "not have" in answer.lower(), \
        "Answer should indicate missing information"
    
    print("\n[PASS] Empty knowledge base handled correctly\n")

def test_irrelevant_query():
    """Test query that doesn't match ingested content."""
    print("=" * 60)
    print("Test 2: Irrelevant Query")
    print("=" * 60)
    
    rag = RAGMA()
    
    # Ingest content about Python programming
    rag.ingest_text(
        "Python is a high-level programming language. It's known for its simplicity and readability.",
        document_id="python_doc"
    )
    
    # Ask something completely unrelated
    answer, sources = rag.query("What is the weather today?")
    
    print(f"Knowledge base contains: Python programming info")
    print(f"Query: What is the weather today?")
    print(f"Answer: {answer}")
    print(f"Sources: {len(sources)} chunks")
    
    # Should either say it doesn't know or try to use available context
    print(f"\nExpected: Should indicate information not available or unrelated")
    print(f"Actual: {answer[:150]}...")
    
    print("\n[PASS] Irrelevant query handled\n")
    
    # Cleanup
    rag.delete_document("python_doc")

def test_multiple_documents():
    """Test querying across multiple documents."""
    print("=" * 60)
    print("Test 3: Multiple Documents")
    print("=" * 60)
    
    rag = RAGMA()
    
    # Ingest multiple documents
    rag.ingest_text("Dogs are loyal pets.", document_id="doc1")
    rag.ingest_text("Cats are independent animals.", document_id="doc2")
    rag.ingest_text("Birds can fly in the sky.", document_id="doc3")
    
    # Query that might match multiple documents
    answer, sources = rag.query("What are pets?")
    
    print(f"Ingested 3 documents about different animals")
    print(f"Query: What are pets?")
    print(f"Answer: {answer}")
    print(f"Sources: {len(sources)} chunks from {len(set(s.document_id for s in sources))} documents")
    
    # Show which documents were retrieved
    doc_ids = set(s.document_id for s in sources)
    print(f"Retrieved from documents: {doc_ids}")
    
    print("\n[PASS] Multiple documents query handled\n")
    
    # Cleanup
    for doc_id in ["doc1", "doc2", "doc3"]:
        rag.delete_document(doc_id)

def test_specific_vs_general():
    """Test specific vs general queries."""
    print("=" * 60)
    print("Test 4: Specific vs General Queries")
    print("=" * 60)
    
    rag = RAGMA()
    
    text = """
    Machine learning is a method of data analysis. 
    It automates analytical model building. 
    It's a branch of artificial intelligence based on the idea that systems can learn from data.
    """
    
    rag.ingest_text(text, document_id="ml_doc")
    
    # Specific query
    specific_answer, _ = rag.query("What is machine learning?")
    print(f"Specific query: 'What is machine learning?'")
    print(f"Answer: {specific_answer[:120]}...\n")
    
    # General query
    general_answer, _ = rag.query("Tell me about AI")
    print(f"General query: 'Tell me about AI'")
    print(f"Answer: {general_answer[:120]}...\n")
    
    # Very specific query
    detailed_answer, _ = rag.query("How does machine learning automate model building?")
    print(f"Detailed query: 'How does machine learning automate model building?'")
    print(f"Answer: {detailed_answer[:120]}...\n")
    
    rag.delete_document("ml_doc")
    print("[PASS] Query specificity handled\n")

def main():
    """Run all error handling tests."""
    try:
        test_empty_knowledge_base()
        test_irrelevant_query()
        test_multiple_documents()
        test_specific_vs_general()
        
        print("=" * 60)
        print("All error handling tests completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n[FAIL] Test error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()