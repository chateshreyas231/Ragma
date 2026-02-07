"""
CI-friendly regression tests using pytest.
"""
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from rag_ma import RAGMA


@pytest.fixture
def rag_instance():
    """Create RAG instance for testing."""
    return RAGMA()


@pytest.mark.regression
def test_basic_qa_regression(rag_instance):
    """Regression test: Basic Q&A should work."""
    rag_instance.ingest_text(
        "Python is a programming language.",
        document_id="regression_basic"
    )
    answer, sources = rag_instance.query("What is Python?")

    assert len(sources) > 0, "Should retrieve sources"
    assert "programming" in answer.lower() or "language" in answer.lower(), \
        "Answer should mention programming or language"

    rag_instance.delete_document("regression_basic")


@pytest.mark.regression
def test_empty_kb_regression(rag_instance):
    """Regression test: Empty KB should handle gracefully."""
    answer, sources = rag_instance.query("What is AI?")

    assert len(sources) == 0, "Should have no sources"
    assert "don't have" in answer.lower() or "not have" in answer.lower(), \
        "Should indicate no information"


@pytest.mark.regression
def test_large_document_regression(rag_instance):
    """Regression test: Large documents should chunk correctly."""
    large_text = "Machine learning is AI. " * 1000
    num_chunks = rag_instance.ingest_text(
        large_text,
        document_id="regression_large"
    )

    assert num_chunks > 1, "Large document should create multiple chunks"

    answer, sources = rag_instance.query("What is machine learning?")
    assert len(sources) > 0, "Should retrieve from large document"

    rag_instance.delete_document("regression_large")

