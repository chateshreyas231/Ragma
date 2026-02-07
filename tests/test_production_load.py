"""
Production load testing with realistic enterprise scenarios.
"""
import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rag_ma import RAGMA


class ProductionLoadTester:
    """Simulate production load patterns."""

    def simulate_daily_workload(self, hours: int = 24, queries_per_hour: int = 100):
        """Simulate a day's worth of queries."""
        print(f"Simulating {hours} hours of production load...")
        print(f"Queries per hour: {queries_per_hour}")

        rag = RAGMA()

        # Setup: ingest enterprise documents
        enterprise_docs = [
            "Company policy on remote work and flexible hours.",
            "HR guidelines for employee onboarding and offboarding.",
            "IT security protocols and password requirements.",
            "Financial reporting procedures and budget approval process.",
            "Product development lifecycle and release management.",
        ] * 20  # 100 documents

        print("\nSetting up knowledge base...")
        for i, doc in enumerate(enterprise_docs):
            rag.ingest_text(doc, document_id=f"enterprise_doc_{i}")

        # Simulate queries over time
        total_queries = hours * queries_per_hour
        query_times = []
        errors = 0

        print(f"\nRunning {total_queries} queries...")
        start_time = time.time()

        for i in range(total_queries):
            # Simulate realistic query patterns
            queries = [
                "What is the remote work policy?",
                "How do I onboard a new employee?",
                "What are the password requirements?",
                "What is the budget approval process?",
                "How does product release work?",
            ]
            query = queries[i % len(queries)]

            try:
                q_start = time.time()
                answer, sources = rag.query(query)
                q_time = time.time() - q_start
                query_times.append(q_time)

                if (i + 1) % 100 == 0:
                    elapsed = time.time() - start_time
                    rate = (i + 1) / elapsed
                    print(f"  Processed {i+1}/{total_queries} queries ({rate:.1f} queries/sec)")
            except Exception as e:
                errors += 1
                print(f"  Error on query {i+1}: {e}")

        total_time = time.time() - start_time

        # Report
        print("\n" + "=" * 60)
        print("Production Load Test Results")
        print("=" * 60)
        print(f"Total queries: {total_queries}")
        print(f"Total time: {total_time:.2f}s")
        if query_times:
            print(f"Average query time: {sum(query_times)/len(query_times)*1000:.2f}ms")
            print(f"P95 query time: {sorted(query_times)[int(len(query_times)*0.95)]*1000:.2f}ms")
            print(f"P99 query time: {sorted(query_times)[int(len(query_times)*0.99)]*1000:.2f}ms")
        print(f"Throughput: {total_queries/total_time:.2f} queries/second")
        print(f"Errors: {errors} ({errors/total_queries*100:.2f}%)")

        # Cleanup
        for i in range(len(enterprise_docs)):
            rag.delete_document(f"enterprise_doc_{i}")


if __name__ == "__main__":
    tester = ProductionLoadTester()
    tester.simulate_daily_workload(hours=1, queries_per_hour=10)  # Start small

