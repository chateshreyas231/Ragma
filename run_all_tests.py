"""
Master test runner for all test suites.
"""
import sys
from pathlib import Path

# Add benchmarks to path
sys.path.insert(0, str(Path(__file__).parent / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parent / "tests"))


def main():
    """Run all test suites."""
    print("=" * 60)
    print("RAG MA Comprehensive Testing")
    print("=" * 60)

    # 1. Regression tests
    print("\n[1/4] Running Regression Tests...")
    try:
        from test_regression import RegressionTestSuite
        regression = RegressionTestSuite()
        regression.run_regression_tests()
    except Exception as e:
        print(f"Error running regression tests: {e}")

    # 2. Benchmark tests (small subset)
    print("\n[2/4] Running Benchmark Tests...")
    try:
        from hotpotqa_benchmark import HotpotQABenchmark
        benchmark = HotpotQABenchmark()
        benchmark.run_benchmark(limit=10)  # Small for testing
    except Exception as e:
        print(f"Error running benchmark tests: {e}")
        print("Note: Benchmark tests require dataset downloads")

    # 3. Enterprise scale tests
    print("\n[3/4] Running Enterprise Scale Tests...")
    try:
        from test_enterprise_scale import EnterpriseScaleTester
        enterprise = EnterpriseScaleTester()
        enterprise.test_large_document_ingestion([1, 5])  # Start small
        enterprise.test_multi_document_knowledge_base(num_docs=50)  # Reduced for testing
    except Exception as e:
        print(f"Error running enterprise scale tests: {e}")

    # 4. Production load tests
    print("\n[4/4] Running Production Load Tests...")
    try:
        from test_production_load import ProductionLoadTester
        load = ProductionLoadTester()
        load.simulate_daily_workload(hours=1, queries_per_hour=10)
    except Exception as e:
        print(f"Error running production load tests: {e}")

    print("\n" + "=" * 60)
    print("All Tests Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()


