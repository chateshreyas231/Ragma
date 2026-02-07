"""
Regression test suite to prevent breaking changes.
Tests known-good queries and expected behaviors.
"""
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from rag_ma import RAGMA
import json


class RegressionTestSuite:
    """Maintains regression test cases."""

    def __init__(self, test_cases_file: str = "tests/regression_cases.json"):
        self.test_cases_file = Path(test_cases_file)
        self.test_cases = self.load_test_cases()

    def load_test_cases(self) -> list:
        """Load regression test cases."""
        if not self.test_cases_file.exists():
            # Create default test cases
            default_cases = [
                {
                    "name": "basic_qa",
                    "document": "Python is a programming language. It's used for web development, data science, and automation.",
                    "query": "What is Python?",
                    "expected_keywords": ["programming", "language"],
                    "min_answer_length": 20
                },
                {
                    "name": "multi_chunk_retrieval",
                    "document": "Machine learning is part of AI. " * 50,  # Long document
                    "query": "What is machine learning?",
                    "min_sources": 1,
                    "expected_keywords": ["machine", "learning"]
                },
                {
                    "name": "empty_kb_handling",
                    "document": None,
                    "query": "What is AI?",
                    "expected_behavior": "no_information",
                    "expected_sources": 0
                }
            ]
            self.test_cases_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.test_cases_file, 'w') as f:
                json.dump(default_cases, f, indent=2)
            return default_cases

        with open(self.test_cases_file, 'r') as f:
            return json.load(f)

    def run_regression_tests(self):
        """Run all regression tests."""
        rag = RAGMA()
        results = {
            'passed': 0,
            'failed': 0,
            'failures': []
        }

        print("=" * 60)
        print("Regression Test Suite")
        print("=" * 60)

        for i, test_case in enumerate(self.test_cases):
            print(f"\n[{i+1}/{len(self.test_cases)}] {test_case['name']}")

            try:
                # Setup
                if test_case.get('document'):
                    rag.ingest_text(
                        test_case['document'],
                        document_id=f"regression_{test_case['name']}"
                    )

                # Execute
                answer, sources = rag.query(test_case['query'])

                # Assertions
                passed = True
                failure_reasons = []

                # Check expected keywords
                if 'expected_keywords' in test_case:
                    answer_lower = answer.lower()
                    for keyword in test_case['expected_keywords']:
                        if keyword.lower() not in answer_lower:
                            passed = False
                            failure_reasons.append(f"Missing keyword: {keyword}")

                # Check answer length
                if 'min_answer_length' in test_case:
                    if len(answer) < test_case['min_answer_length']:
                        passed = False
                        failure_reasons.append(f"Answer too short: {len(answer)} < {test_case['min_answer_length']}")

                # Check sources
                if 'expected_sources' in test_case:
                    if len(sources) != test_case['expected_sources']:
                        passed = False
                        failure_reasons.append(f"Wrong source count: {len(sources)} != {test_case['expected_sources']}")

                if 'min_sources' in test_case:
                    if len(sources) < test_case['min_sources']:
                        passed = False
                        failure_reasons.append(f"Insufficient sources: {len(sources)} < {test_case['min_sources']}")
                
                # Check max sources (for multi-chunk scenarios)
                if 'max_sources' in test_case:
                    if len(sources) > test_case['max_sources']:
                        passed = False
                        failure_reasons.append(f"Too many sources: {len(sources)} > {test_case['max_sources']}")

                # Check empty KB behavior
                if test_case.get('expected_behavior') == 'no_information':
                    if len(sources) != 0:
                        passed = False
                        failure_reasons.append(f"Expected no sources, got {len(sources)}")
                    if 'don\'t have' not in answer.lower() and 'not have' not in answer.lower():
                        passed = False
                        failure_reasons.append("Should indicate no information available")

                # Result
                if passed:
                    results['passed'] += 1
                    print(f"  [PASS] {test_case['name']}")
                else:
                    results['failed'] += 1
                    results['failures'].append({
                        'name': test_case['name'],
                        'reasons': failure_reasons
                    })
                    print(f"  [FAIL] {test_case['name']}")
                    for reason in failure_reasons:
                        print(f"    - {reason}")

                # Cleanup
                if test_case.get('document'):
                    rag.delete_document(f"regression_{test_case['name']}")

            except Exception as e:
                results['failed'] += 1
                results['failures'].append({
                    'name': test_case['name'],
                    'error': str(e)
                })
                print(f"  [ERROR] {test_case['name']}: {e}")

        # Summary
        print("\n" + "=" * 60)
        print("Regression Test Summary")
        print("=" * 60)
        print(f"Passed: {results['passed']}/{len(self.test_cases)}")
        print(f"Failed: {results['failed']}/{len(self.test_cases)}")

        if results['failures']:
            print("\nFailures:")
            for failure in results['failures']:
                print(f"  - {failure['name']}")
                if 'reasons' in failure:
                    for reason in failure['reasons']:
                        print(f"    {reason}")
                if 'error' in failure:
                    print(f"    Error: {failure['error']}")

        return results


if __name__ == "__main__":
    suite = RegressionTestSuite()
    suite.run_regression_tests()

