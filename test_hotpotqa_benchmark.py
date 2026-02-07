#!/usr/bin/env python3
"""Test HotpotQA benchmark with enhanced chunking (Part 5)."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_hotpotqa_benchmark():
    """Test HotpotQA benchmark with a small sample."""
    print("=" * 60)
    print("HotpotQA Benchmark Test (Enhanced Chunking)")
    print("=" * 60)
    
    try:
        from benchmarks.hotpotqa_benchmark import HotpotQABenchmark
        
        print("\n[1/2] Initializing benchmark...")
        benchmark = HotpotQABenchmark()
        print("✓ Benchmark initialized")
        
        print("\n[2/2] Running benchmark (10 questions)...")
        print("Note: This requires HuggingFace login and dataset download")
        print("      Run: huggingface-cli login")
        print()
        
        results = benchmark.run_benchmark(
            split="validation",
            limit=10,  # Small sample for quick test
            use_enhanced_retrieval=True
        )
        
        print("\n" + "=" * 60)
        print("Benchmark Results Summary")
        print("=" * 60)
        
        if results:
            for key, value in results.items():
                if isinstance(value, float):
                    print(f"{key}: {value:.4f}")
                elif isinstance(value, list):
                    if value:
                        # Check if all items are numeric
                        try:
                            numeric_values = [v for v in value if isinstance(v, (int, float))]
                            if numeric_values:
                                avg = sum(numeric_values) / len(numeric_values)
                                print(f"{key}: {avg:.4f} (from {len(numeric_values)} samples)")
                            else:
                                print(f"{key}: {value} (from {len(value)} samples)")
                        except (TypeError, ValueError):
                            print(f"{key}: {value} (from {len(value)} samples)")
                    else:
                        print(f"{key}: N/A (no data)")
                elif isinstance(value, (int, str, bool)):
                    print(f"{key}: {value}")
                else:
                    print(f"{key}: {value}")
        else:
            print("No results returned. Check if dataset was loaded successfully.")
        
        print("=" * 60)
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        print("\nMake sure dependencies are installed:")
        print("  pip install datasets sentence-transformers spacy")
        print("  python -m spacy download en_core_web_sm")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_hotpotqa_benchmark()
    sys.exit(0 if success else 1)

