#!/usr/bin/env python3
"""Quick test script for RAG MA - verifies basic functionality."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_ma import RAGMA

def test_basic_rag():
    """Test basic RAG pipeline."""
    print("=" * 60)
    print("RAG MA Quick Test")
    print("=" * 60)
    
    # Initialize RAG MA
    print("\n[1/3] Initializing RAG MA...")
    try:
        rag = RAGMA()
        print("✓ RAG MA initialized successfully")
    except Exception as e:
        print(f"✗ Failed to initialize: {e}")
        return False
    
    # Test 1: Basic ingestion and query
    print("\n[2/3] Testing basic ingestion and query...")
    try:
        rag.ingest_text(
            "Python is a programming language. It's used for web development, data science, and automation. "
            "Python was created by Guido van Rossum and first released in 1991.",
            document_id="test_doc_1"
        )
        answer, sources = rag.query("What is Python?")
        print(f"  Query: What is Python?")
        print(f"  Answer: {answer[:150]}...")
        print(f"  Sources: {len(sources)} chunks retrieved")
        if len(sources) > 0:
            print("✓ Basic test passed")
        else:
            print("⚠ Warning: No sources retrieved")
    except Exception as e:
        print(f"✗ Basic test failed: {e}")
        return False
    
    # Test 2: Multi-document query
    print("\n[3/3] Testing multi-document query...")
    try:
        rag.ingest_text(
            "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
            document_id="test_doc_2"
        )
        rag.ingest_text(
            "Deep learning uses neural networks with multiple layers to process complex patterns.",
            document_id="test_doc_3"
        )
        answer, sources = rag.query("What is the difference between machine learning and deep learning?")
        print(f"  Query: What is the difference between machine learning and deep learning?")
        print(f"  Answer: {answer[:150]}...")
        print(f"  Sources: {len(sources)} chunks retrieved")
        if len(sources) > 0:
            print("✓ Multi-document test passed")
        else:
            print("⚠ Warning: No sources retrieved")
    except Exception as e:
        print(f"✗ Multi-document test failed: {e}")
        return False
    
    # Cleanup
    print("\n[Cleanup] Removing test documents...")
    try:
        rag.chunk_manager.delete_document("test_doc_1")
        rag.chunk_manager.delete_document("test_doc_2")
        rag.chunk_manager.delete_document("test_doc_3")
        print("✓ Cleanup completed")
    except Exception as e:
        print(f"⚠ Cleanup warning: {e}")
    
    print("\n" + "=" * 60)
    print("✓ All quick tests passed!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = test_basic_rag()
    sys.exit(0 if success else 1)


