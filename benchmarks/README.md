# Benchmark Testing

This directory contains benchmark testing frameworks for RAG MA.

## Available Benchmarks

### HotpotQA
Multi-hop question answering benchmark with supporting facts.

**Usage:**
```bash
python benchmarks/hotpotqa_benchmark.py
```

**Dataset:** Automatically downloads from HotpotQA repository (or place manually in `data/hotpotqa/`)

### FEVER
Fact Extraction and VERification benchmark for fact checking.

**Usage:**
```bash
python benchmarks/fever_benchmark.py
```

**Dataset Setup:**
1. Visit https://fever.ai/dataset/fever.html
2. Download the `fever_dev.jsonl` file (or other splits as needed)
3. Place it in `data/fever/fever_dev.jsonl`

The benchmark will provide clear instructions if the dataset is not found.

## Metrics Tracked

- **Exact Match Rate**: Percentage of answers that exactly match ground truth
- **F1 Score**: Token-level F1 score between predicted and ground truth
- **Groundedness**: How much of the answer is grounded in retrieved sources
- **Hallucination Rate**: Percentage of answers with unsupported information
- **Latency**: Query response time (average, P95, P99)
- **Retrieval Recall**: For HotpotQA, how many supporting facts were retrieved

## Running Benchmarks

```bash
# Run HotpotQA benchmark (50 questions)
python benchmarks/hotpotqa_benchmark.py

# Run FEVER benchmark (50 claims)
python benchmarks/fever_benchmark.py
```

## Custom Benchmarks

Use `BenchmarkMetrics` class to create custom benchmarks:

```python
from benchmarks.benchmark_runner import BenchmarkMetrics
from rag_ma import RAGMA

metrics = BenchmarkMetrics()
rag = RAGMA()

# Your test loop
for question, ground_truth in test_data:
    answer, sources = rag.query(question)
    metrics.add_result(answer, ground_truth, sources, latency)
    
# Get results
summary = metrics.get_summary()
```


