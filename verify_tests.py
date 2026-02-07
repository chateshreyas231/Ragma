#!/usr/bin/env python3
"""Quick verification that all test files can be imported."""
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("Verifying test imports...")
print("=" * 60)

# Test imports
try:
    from rag_ma import RAGMA
    print("OK: rag_ma import successful")
except ImportError as e:
    print(f"ERROR: rag_ma import failed: {e}")
    sys.exit(1)

try:
    from benchmarks.benchmark_runner import BenchmarkMetrics
    print("OK: BenchmarkMetrics import successful")
except ImportError as e:
    print(f"ERROR: BenchmarkMetrics import failed: {e}")
    sys.exit(1)

try:
    from tests.test_regression import RegressionTestSuite
    print("OK: RegressionTestSuite import successful")
except ImportError as e:
    print(f"ERROR: RegressionTestSuite import failed: {e}")
    sys.exit(1)

try:
    from tests.test_enterprise_scale import EnterpriseScaleTester
    print("OK: EnterpriseScaleTester import successful")
except ImportError as e:
    print(f"ERROR: EnterpriseScaleTester import failed: {e}")
    sys.exit(1)

try:
    from tests.test_production_load import ProductionLoadTester
    print("OK: ProductionLoadTester import successful")
except ImportError as e:
    print(f"ERROR: ProductionLoadTester import failed: {e}")
    sys.exit(1)

print("=" * 60)
print("All imports successful! Tests are ready to run.")
print("=" * 60)


