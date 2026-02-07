"""
Enterprise-scale testing for large document retrieval.
Simulates production workloads with large document sets.
"""
import sys
import os
import time
import random
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rag_ma import RAGMA

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("Warning: psutil not available. Memory tracking will be disabled.")


class EnterpriseScaleTester:
    """Test RAG MA with enterprise-scale workloads."""

    def __init__(self):
        self.results = {
            'ingestion_times': [],
            'query_times': [],
            'memory_usage': [],
            'chunk_counts': [],
            'throughput': []
        }

    def generate_large_document(self, size_mb: float = 10) -> str:
        """Generate a large document for testing."""
        # Average word length ~5 chars + space = 6 chars
        # 1MB ≈ 175,000 words
        words_per_mb = 175000
        total_words = int(size_mb * words_per_mb)

        # Generate realistic text
        sentences = [
            "This is a comprehensive document about enterprise systems.",
            "It contains detailed information about various topics.",
            "The content is structured for easy retrieval and understanding.",
            "Each section provides valuable insights and knowledge.",
            "This document serves as a knowledge base for the organization."
        ]

        document = []
        for _ in range(total_words // 10):  # ~10 words per sentence
            document.append(random.choice(sentences))

        return " ".join(document)

    def test_large_document_ingestion(self, doc_sizes_mb: list = [1, 5, 10, 50]):
        """Test ingestion of large documents."""
        print("=" * 60)
        print("Large Document Ingestion Test")
        print("=" * 60)

        rag = RAGMA()

        for size_mb in doc_sizes_mb:
            print(f"\nTesting {size_mb}MB document...")

            # Generate document
            doc = self.generate_large_document(size_mb)

            # Measure memory before
            mem_before = 0
            mem_after = 0
            if PSUTIL_AVAILABLE:
                process = psutil.Process(os.getpid())
                mem_before = process.memory_info().rss / 1024 / 1024  # MB

            # Ingest
            start_time = time.time()
            num_chunks = rag.ingest_text(
                doc,
                document_id=f"large_doc_{size_mb}mb"
            )
            ingestion_time = time.time() - start_time

            # Measure memory after
            if PSUTIL_AVAILABLE:
                mem_after = process.memory_info().rss / 1024 / 1024  # MB
                mem_used = mem_after - mem_before
            else:
                mem_used = 0

            # Store results
            self.results['ingestion_times'].append({
                'size_mb': size_mb,
                'time_seconds': ingestion_time,
                'chunks': num_chunks,
                'memory_mb': mem_used,
                'throughput_mb_per_sec': size_mb / ingestion_time
            })

            print(f"  Chunks created: {num_chunks}")
            print(f"  Ingestion time: {ingestion_time:.2f}s")
            if PSUTIL_AVAILABLE:
                print(f"  Memory used: {mem_used:.2f}MB")
            print(f"  Throughput: {size_mb/ingestion_time:.2f}MB/s")

            # Cleanup
            rag.delete_document(f"large_doc_{size_mb}mb")

    def test_multi_document_knowledge_base(self, num_docs: int = 100, doc_size_kb: int = 100):
        """Test knowledge base with many documents."""
        print("\n" + "=" * 60)
        print(f"Multi-Document Knowledge Base Test ({num_docs} documents)")
        print("=" * 60)

        rag = RAGMA()

        # Generate and ingest documents
        print(f"\nIngesting {num_docs} documents...")
        start_time = time.time()

        for i in range(num_docs):
            doc_text = f"Document {i}: " + "This is document content. " * (doc_size_kb // 20)
            rag.ingest_text(doc_text, document_id=f"doc_{i}")

            if (i + 1) % 10 == 0:
                print(f"  Ingested {i+1}/{num_docs} documents...")

        total_ingestion_time = time.time() - start_time

        # Get stats
        stats = rag.get_stats()
        print(f"\nTotal ingestion time: {total_ingestion_time:.2f}s")
        print(f"Total chunks: {stats.get('total_chunks', 0)}")
        print(f"Average time per document: {total_ingestion_time/num_docs:.3f}s")

        # Test queries
        print(f"\nTesting queries against {num_docs} documents...")
        query_times = []

        test_queries = [
            "What is document 0 about?",
            "What is document 50 about?",
            "What is document 99 about?",
            "What are the documents about?",
        ]

        for query in test_queries:
            start = time.time()
            answer, sources = rag.query(query)
            query_time = time.time() - start
            query_times.append(query_time)

            print(f"  Query: {query[:50]}...")
            print(f"    Time: {query_time*1000:.2f}ms")
            print(f"    Sources: {len(sources)} chunks")

        avg_query_time = sum(query_times) / len(query_times)
        print(f"\nAverage query time: {avg_query_time*1000:.2f}ms")

        # Cleanup
        print(f"\nCleaning up {num_docs} documents...")
        for i in range(num_docs):
            rag.delete_document(f"doc_{i}")

    def test_concurrent_queries(self, num_concurrent: int = 10):
        """Test concurrent query handling."""
        print("\n" + "=" * 60)
        print(f"Concurrent Query Test ({num_concurrent} concurrent)")
        print("=" * 60)

        import concurrent.futures

        rag = RAGMA()

        # Setup: ingest test documents
        for i in range(20):
            rag.ingest_text(
                f"Document {i} contains information about topic {i}.",
                document_id=f"concurrent_doc_{i}"
            )

        def query_worker(query_id):
            """Worker function for concurrent queries."""
            query = f"What is topic {query_id % 20}?"
            start = time.time()
            answer, sources = rag.query(query)
            elapsed = time.time() - start
            return {
                'query_id': query_id,
                'time': elapsed,
                'sources': len(sources)
            }

        # Run concurrent queries
        start_time = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_concurrent) as executor:
            futures = [executor.submit(query_worker, i) for i in range(num_concurrent)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        total_time = time.time() - start_time

        # Analyze results
        query_times = [r['time'] for r in results]
        avg_time = sum(query_times) / len(query_times)
        max_time = max(query_times)
        min_time = min(query_times)

        print(f"\nTotal time for {num_concurrent} queries: {total_time:.2f}s")
        print(f"Average query time: {avg_time*1000:.2f}ms")
        print(f"Min query time: {min_time*1000:.2f}ms")
        print(f"Max query time: {max_time*1000:.2f}ms")
        print(f"Throughput: {num_concurrent/total_time:.2f} queries/second")

        # Cleanup
        for i in range(20):
            rag.delete_document(f"concurrent_doc_{i}")

    def test_retrieval_accuracy_at_scale(self, num_docs: int = 1000):
        """Test retrieval accuracy with large knowledge base."""
        print("\n" + "=" * 60)
        print(f"Retrieval Accuracy at Scale ({num_docs} documents)")
        print("=" * 60)

        rag = RAGMA()

        # Create documents with known topics
        topics = ["AI", "ML", "NLP", "CV", "RL"]
        documents = {}

        print(f"\nCreating {num_docs} documents...")
        for i in range(num_docs):
            topic = topics[i % len(topics)]
            doc_text = f"This document is about {topic}. " * 10
            doc_id = f"scale_doc_{i}"
            rag.ingest_text(doc_text, document_id=doc_id, metadata={'topic': topic})
            documents[doc_id] = topic

        # Test queries for each topic
        correct_retrievals = 0
        total_queries = 0

        for topic in topics:
            query = f"What is {topic}?"
            answer, sources = rag.query(query)

            total_queries += 1
            # Check if retrieved sources match the topic
            retrieved_topics = [s.metadata.get('topic') for s in sources if s.metadata.get('topic')]
            if topic in retrieved_topics:
                correct_retrievals += 1

        accuracy = correct_retrievals / total_queries
        print(f"\nRetrieval accuracy: {accuracy:.2%}")
        print(f"Correct retrievals: {correct_retrievals}/{total_queries}")

        # Cleanup
        for doc_id in documents.keys():
            rag.delete_document(doc_id)

    def run_all_tests(self):
        """Run all enterprise-scale tests."""
        print("=" * 60)
        print("Enterprise-Scale Testing Suite")
        print("=" * 60)

        self.test_large_document_ingestion([1, 5, 10])
        self.test_multi_document_knowledge_base(num_docs=100)
        self.test_concurrent_queries(num_concurrent=10)
        self.test_retrieval_accuracy_at_scale(num_docs=500)

        print("\n" + "=" * 60)
        print("Enterprise-Scale Testing Complete")
        print("=" * 60)


if __name__ == "__main__":
    tester = EnterpriseScaleTester()
    tester.run_all_tests()

