# test_ragma.py
from rag_ma import RAGMA

# Initialize
rag = RAGMA()

# Test 1: Ingest text
print("Test 1: Ingesting text...")
text = "Machine learning is a subset of artificial intelligence. It enables computers to learn from data without being explicitly programmed."
num_chunks = rag.ingest_text(text, document_id="test_doc_1")
print(f"Created {num_chunks} chunks")

# Test 2: Query
print("\nTest 2: Querying...")
answer, sources = rag.query("What is machine learning?")
print(f"Answer: {answer}")
print(f"Retrieved {len(sources)} source chunks")

# Test 3: Multiple queries
print("\nTest 3: Multiple queries...")
queries = [
    "What is machine learning?",
    "How does it work?",
    "What is it a subset of?"
]
for q in queries:
    answer, _ = rag.query(q)
    print(f"Q: {q}\nA: {answer[:100]}...\n")

# Test 4: Statistics
print("\nTest 4: Statistics...")
stats = rag.get_stats()
print(stats)

# Test 5: Delete document
print("\nTest 5: Deleting document...")
rag.delete_document("test_doc_1")
print("Document deleted")