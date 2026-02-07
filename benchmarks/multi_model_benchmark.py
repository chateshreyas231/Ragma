"""
Multi-model benchmark runner for comparing different LLMs.
Tests all models on FEVER and HotpotQA datasets.
"""
import json
import os
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from benchmarks.fever_benchmark import FEVERBenchmark
from benchmarks.hotpotqa_benchmark import HotpotQABenchmark


class MultiModelBenchmark:
    """Run benchmarks across multiple models."""
    
    # Define model configurations
    MODELS = {
        # OpenAI models
        "gpt-4": {
            "type": "openai",
            "model": "gpt-4",
            "embedding": "text-embedding-3-large",
            "cost_per_1k": 0.03,
        },
        "gpt-3.5-turbo": {
            "type": "openai",
            "model": "gpt-3.5-turbo",
            "embedding": "text-embedding-3-small",
            "cost_per_1k": 0.0015,
        },
        "gpt-4o": {
            "type": "openai",
            "model": "gpt-4o",
            "embedding": "text-embedding-3-large",
            "cost_per_1k": 0.01,
        },
        
        # Ollama models (local)
        "llama3.1:8b": {
            "type": "ollama",
            "model": "llama3.1:8b",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        "llama3.1:70b": {
            "type": "ollama",
            "model": "llama3.1:70b",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        "mistral": {
            "type": "ollama",
            "model": "mistral",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        "mixtral": {
            "type": "ollama",
            "model": "mixtral",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        "phi-3": {
            "type": "ollama",
            "model": "phi-3",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        
        # Groq (free tier, very fast)
        "groq-llama3.1-70b": {
            "type": "groq",
            "model": "llama-3.1-70b-versatile",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        "groq-mixtral": {
            "type": "groq",
            "model": "mixtral-8x7b-32768",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        
        # Gemini (free tier)
        "gemini-pro": {
            "type": "gemini",
            "model": "gemini-pro",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
        
        # HuggingFace (free tier)
        "hf-mistral-7b": {
            "type": "huggingface",
            "model": "mistralai/Mistral-7B-Instruct-v0.2",
            "embedding": "local",
            "embedding_model": "all-MiniLM-L6-v2",
            "cost_per_1k": 0.0,
        },
    }
    
    def __init__(self, output_dir: str = "benchmark_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}
    
    def configure_model(self, model_name: str, config: Dict):
        """Temporarily configure environment for a model."""
        # Save current config
        current_env = {}
        for key in ["USE_LOCAL_MODEL", "OLLAMA_MODEL", "OPENAI_MODEL", 
                    "OPENAI_EMBEDDING_MODEL", "USE_LOCAL_EMBEDDINGS", 
                    "LOCAL_EMBEDDING_MODEL", "USE_GROQ", "GROQ_MODEL",
                    "USE_GEMINI", "GEMINI_MODEL", "USE_HUGGINGFACE", "HF_MODEL"]:
            current_env[key] = os.environ.get(key)
        
        # Set new config
        if config["type"] == "openai":
            os.environ["USE_LOCAL_MODEL"] = "false"
            os.environ["USE_GROQ"] = "false"
            os.environ["USE_GEMINI"] = "false"
            os.environ["USE_HUGGINGFACE"] = "false"
            os.environ["OPENAI_MODEL"] = config["model"]
            os.environ["OPENAI_EMBEDDING_MODEL"] = config["embedding"]
            os.environ["USE_LOCAL_EMBEDDINGS"] = "false"
        elif config["type"] == "ollama":
            os.environ["USE_LOCAL_MODEL"] = "true"
            os.environ["USE_GROQ"] = "false"
            os.environ["USE_GEMINI"] = "false"
            os.environ["USE_HUGGINGFACE"] = "false"
            os.environ["OLLAMA_MODEL"] = config["model"]
            os.environ["USE_LOCAL_EMBEDDINGS"] = "true"
            os.environ["LOCAL_EMBEDDING_MODEL"] = config.get("embedding_model", "all-MiniLM-L6-v2")
        elif config["type"] == "groq":
            os.environ["USE_LOCAL_MODEL"] = "false"
            os.environ["USE_GROQ"] = "true"
            os.environ["USE_GEMINI"] = "false"
            os.environ["USE_HUGGINGFACE"] = "false"
            os.environ["GROQ_MODEL"] = config["model"]
            os.environ["USE_LOCAL_EMBEDDINGS"] = "true"
            os.environ["LOCAL_EMBEDDING_MODEL"] = config.get("embedding_model", "all-MiniLM-L6-v2")
        elif config["type"] == "gemini":
            os.environ["USE_LOCAL_MODEL"] = "false"
            os.environ["USE_GROQ"] = "false"
            os.environ["USE_GEMINI"] = "true"
            os.environ["USE_HUGGINGFACE"] = "false"
            os.environ["GEMINI_MODEL"] = config["model"]
            os.environ["USE_LOCAL_EMBEDDINGS"] = "true"
            os.environ["LOCAL_EMBEDDING_MODEL"] = config.get("embedding_model", "all-MiniLM-L6-v2")
        elif config["type"] == "huggingface":
            os.environ["USE_LOCAL_MODEL"] = "false"
            os.environ["USE_GROQ"] = "false"
            os.environ["USE_GEMINI"] = "false"
            os.environ["USE_HUGGINGFACE"] = "true"
            os.environ["HF_MODEL"] = config["model"]
            os.environ["USE_LOCAL_EMBEDDINGS"] = "true"
            os.environ["LOCAL_EMBEDDING_MODEL"] = config.get("embedding_model", "all-MiniLM-L6-v2")
        
        return current_env
    
    def restore_config(self, saved_env: Dict):
        """Restore previous environment configuration."""
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    
    def run_fever_benchmark(self, model_name: str, limit: int = 50) -> Dict:
        """Run FEVER benchmark for a model."""
        print(f"\n{'='*60}")
        print(f"Running FEVER benchmark: {model_name}")
        print(f"{'='*60}")
        
        benchmark = FEVERBenchmark()
        results = benchmark.run_benchmark(limit=limit)
        return results
    
    def run_hotpotqa_benchmark(self, model_name: str, limit: int = 10) -> Dict:
        """Run HotpotQA benchmark for a model."""
        print(f"\n{'='*60}")
        print(f"Running HotpotQA benchmark: {model_name}")
        print(f"{'='*60}")
        
        benchmark = HotpotQABenchmark()
        results = benchmark.run_benchmark(split="validation", limit=limit)
        return results
    
    def run_all_benchmarks(self, models: Optional[List[str]] = None, 
                          fever_limit: int = 50, 
                          hotpotqa_limit: int = 10):
        """Run all benchmarks for specified models."""
        if models is None:
            models = list(self.MODELS.keys())
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_results = {
            "timestamp": timestamp,
            "models": {},
            "summary": {}
        }
        
        for model_name in models:
            if model_name not in self.MODELS:
                print(f"⚠️  Unknown model: {model_name}, skipping...")
                continue
            
            config = self.MODELS[model_name]
            saved_env = self.configure_model(model_name, config)
            
            try:
                model_results = {
                    "config": config,
                    "fever": {},
                    "hotpotqa": {}
                }
                
                # Run FEVER
                try:
                    fever_results = self.run_fever_benchmark(model_name, limit=fever_limit)
                    model_results["fever"] = fever_results
                except Exception as e:
                    print(f"❌ FEVER benchmark failed for {model_name}: {e}")
                    import traceback
                    traceback.print_exc()
                    model_results["fever"] = {"error": str(e)}
                
                # Run HotpotQA
                try:
                    hotpotqa_results = self.run_hotpotqa_benchmark(model_name, limit=hotpotqa_limit)
                    model_results["hotpotqa"] = hotpotqa_results
                except Exception as e:
                    print(f"❌ HotpotQA benchmark failed for {model_name}: {e}")
                    import traceback
                    traceback.print_exc()
                    model_results["hotpotqa"] = {"error": str(e)}
                
                all_results["models"][model_name] = model_results
                
            finally:
                self.restore_config(saved_env)
        
        # Calculate summary statistics
        all_results["summary"] = self._calculate_summary(all_results["models"])
        
        # Save results
        output_file = self.output_dir / f"benchmark_results_{timestamp}.json"
        with open(output_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Print summary
        self._print_summary(all_results)
        
        print(f"\n✅ Results saved to: {output_file}")
        
        return all_results
    
    def _calculate_summary(self, models_results: Dict) -> Dict:
        """Calculate summary statistics across all models."""
        summary = {}
        
        for dataset in ["fever", "hotpotqa"]:
            summary[dataset] = {}
            for metric in ["accuracy", "avg_f1", "avg_latency_ms"]:
                values = []
                for model_name, results in models_results.items():
                    if dataset in results and metric in results[dataset] and "error" not in results[dataset]:
                        try:
                            val = results[dataset][metric]
                            if isinstance(val, (int, float)):
                                values.append((model_name, val))
                        except (KeyError, TypeError):
                            pass
                
                if values:
                    if metric == "avg_latency_ms":
                        best = min(values, key=lambda x: x[1])
                        worst = max(values, key=lambda x: x[1])
                    else:
                        best = max(values, key=lambda x: x[1])
                        worst = min(values, key=lambda x: x[1])
                    
                    summary[dataset][metric] = {
                        "best": {"model": best[0], "value": best[1]},
                        "worst": {"model": worst[0], "value": worst[1]},
                        "average": sum(val for _, val in values) / len(values),  # Fixed: removed [1] since val is already the value
                        "count": len(values),
                    }
        
        return summary
    
    def _print_summary(self, results: Dict):
        """Print summary of all benchmark results."""
        print("\n" + "="*60)
        print("BENCHMARK SUMMARY - ALL MODELS")
        print("="*60)
        
        for dataset in ["fever", "hotpotqa"]:
            print(f"\n{dataset.upper()} Results:")
            print("-" * 60)
            
            # Create comparison table
            print(f"{'Model':<25} {'Accuracy':<12} {'F1':<12} {'Latency (ms)':<15}")
            print("-" * 60)
            
            for model_name, model_results in results["models"].items():
                if dataset in model_results and "error" not in model_results[dataset]:
                    try:
                        acc = model_results[dataset].get("accuracy", 0)
                        if isinstance(acc, (int, float)):
                            acc = acc * 100
                        else:
                            acc = 0
                        f1 = model_results[dataset].get("avg_f1", 0) or 0
                        latency = model_results[dataset].get("avg_latency_ms", 0) or 0
                        print(f"{model_name:<25} {acc:>10.2f}% {f1:>10.4f} {latency:>13.2f}")
                    except (KeyError, TypeError):
                        print(f"{model_name:<25} {'N/A':<12} {'N/A':<12} {'N/A':<15}")
        
        print("\n" + "="*60)


if __name__ == "__main__":
    benchmark = MultiModelBenchmark()
    
    # Test specific models (or all if None)
    # Uncomment models you want to test:
    models_to_test = [
        # "gpt-3.5-turbo",  # Cheap OpenAI
        # "gpt-4",          # Expensive but accurate
        #"llama3.1:8b",    # Free local
        "mistral",        # Free local
        # "groq-llama3.1-70b",  # Free, very fast
        # "gemini-pro",     # Free Google
        # "hf-mistral-7b",  # Free HuggingFace
    ]
    
    results = benchmark.run_all_benchmarks(
        models=models_to_test,
        fever_limit=50,
        hotpotqa_limit=10
    )

