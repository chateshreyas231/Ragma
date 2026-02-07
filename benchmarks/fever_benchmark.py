"""
FEVER (Fact Extraction and VERification) benchmark.
"""
import sys
import os
import json
import time
from pathlib import Path
from typing import List, Dict, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    print("Warning: datasets library not available. Install with: pip install datasets")

from benchmarks.benchmark_runner import BenchmarkMetrics
from rag_ma import RAGMA
from rag_ma.vector_store.interface import DocumentChunk


class FEVERBenchmark:
    """Run FEVER benchmark."""

    def __init__(self, data_path: str = "data/fever"):
        self.data_path = Path(data_path)
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.metrics = BenchmarkMetrics()

    def load_huggingface_dataset(self, split: str = "validation", limit: int = None):
        """Load FEVER dataset from HuggingFace.
        
        Args:
            split: Dataset split ('train', 'validation', 'test')
            limit: Maximum number of samples to load (None for all)
            
        Returns:
            List of claim-label-evidence pairs
        """
        if not DATASETS_AVAILABLE:
            print("Error: datasets library required. Install with: pip install datasets")
            return None
        
        # Try different possible dataset identifiers
        dataset_names = [
            "fever/fever",
            "fever",
            "allenai/fever"
        ]
        
        for dataset_name in dataset_names:
            try:
                print(f"Loading FEVER {split} dataset from HuggingFace ({dataset_name})...")
                dataset = load_dataset(dataset_name, split=split)
                
                if limit:
                    dataset = dataset.select(range(min(limit, len(dataset))))
                
                print(f"Loaded {len(dataset)} claims")
                return dataset
            except Exception as e:
                if dataset_name == dataset_names[-1]:
                    # Last attempt failed
                    print(f"Error loading dataset from HuggingFace: {e}")
                    print("Falling back to local file...")
                continue
        
        return None

    def load_local_dataset(self, subset: str = "dev", limit: int = 100):
        """Load FEVER dataset from local JSONL file.
        
        Args:
            subset: Dataset subset ('dev', 'train', 'test')
            limit: Maximum number of samples to load
            
        Returns:
            List of claim-label-evidence pairs
        """
        file_path = self.data_path / f"fever_{subset}.jsonl"

        if not file_path.exists():
            return None

        data = []
        try:
            with open(file_path, 'r') as f:
                for line in f:
                    data.append(json.loads(line))
                    if limit and len(data) >= limit:
                        break
        except Exception as e:
            print(f"Error loading FEVER dataset from file: {e}")
            return None

        return data

    def load_dataset(self, subset: str = "dev", limit: int = 100):
        """Load FEVER dataset, trying HuggingFace first, then local file.
        
        Args:
            subset: Dataset subset ('dev', 'train', 'test')
            limit: Maximum number of samples to load
            
        Returns:
            List of claim-label-evidence pairs
        """
        # Map subset to HuggingFace split names
        split_map = {
            "dev": "validation",
            "train": "train",
            "test": "test"
        }
        hf_split = split_map.get(subset, "validation")
        
        # Try HuggingFace first
        if DATASETS_AVAILABLE:
            hf_data = self.load_huggingface_dataset(split=hf_split, limit=limit)
            if hf_data is not None:
                # Convert HuggingFace format to expected format
                data = []
                for item in hf_data:
                    data.append({
                        'claim': item.get('claim', ''),
                        'label': item.get('label', 'NOT_ENOUGH_INFO'),
                        'evidence': item.get('evidence', [])
                    })
                return data
        
        # Fall back to local file
        local_data = self.load_local_dataset(subset=subset, limit=limit)
        if local_data is not None:
            return local_data
        
        # If both failed, print helpful message
        print(f"\n{'='*60}")
        print(f"FEVER Dataset Not Found")
        print(f"{'='*60}")
        print(f"\nTo run the FEVER benchmark, you need to download the dataset:")
        print(f"\n1. Visit: https://fever.ai/dataset/fever.html")
        print(f"2. Download the '{subset}' split (fever_{subset}.jsonl)")
        print(f"3. Place it at: {self.data_path / f'fever_{subset}.jsonl'}")
        print(f"\nExample:")
        print(f"  mkdir -p {self.data_path}")
        print(f"  # After downloading, move the file:")
        print(f"  mv fever_{subset}.jsonl {self.data_path / f'fever_{subset}.jsonl'}")
        print(f"\nNote: The FEVER dataset is not currently available via HuggingFace.")
        print(f"{'='*60}\n")
        return []

    def prepare_knowledge_base(self, rag: RAGMA, claim_data: Dict):
        """Prepare knowledge base for FEVER claim.
        
        Note: FEVER dataset only contains sentence IDs, not actual Wikipedia text.
        This method creates placeholder documents based on the claim.
        For a full benchmark, you would need to ingest Wikipedia articles.
        
        Args:
            rag: RAGMA instance
            claim_data: Dictionary with 'claim' and 'evidence' fields
        """
        claim = claim_data.get('claim', '')
        evidence = claim_data.get('evidence', [])
        
        # Extract Wikipedia titles from evidence if available
        # FEVER evidence format: [[title, sentence_id], ...]
        wiki_titles = set()
        if isinstance(evidence, list):
            for ev_item in evidence:
                if isinstance(ev_item, list) and len(ev_item) >= 1:
                    title = ev_item[0] if isinstance(ev_item[0], str) else str(ev_item[0])
                    if title:
                        wiki_titles.add(title)
        
        # If no evidence titles, try to extract entities from claim
        if not wiki_titles:
            # Simple heuristic: use claim as a document
            # In a real scenario, you'd use NER or entity extraction
            wiki_titles.add("General Knowledge")
        
        # Create simple documents from titles
        # In production, you'd fetch actual Wikipedia articles
        all_chunks = []
        for title in wiki_titles:
            doc_id = f"fever_{title.replace(' ', '_')}"
            
            # Create a simple document from the claim and title
            # This is a placeholder - in reality you'd fetch Wikipedia content
            content = f"{title}. {claim} This is a placeholder document. In a full FEVER benchmark, you would ingest actual Wikipedia articles."
            
            chunk = DocumentChunk(
                content=content,
                chunk_id=f"{doc_id}_chunk_0",
                document_id=doc_id,
                chunk_index=0,
                metadata={"title": title, "source": "fever_placeholder"}
            )
            
            # Get embedding
            embedding = rag.embedding_provider.embed_text(content)
            
            # Add to vector store
            rag.vector_store.add_chunks([chunk], [embedding])
            all_chunks.append(chunk)
        
        return all_chunks

    def run_benchmark(self, limit: int = 100):
        """Run FEVER benchmark."""
        print("=" * 60)
        print("FEVER Benchmark")
        print("=" * 60)

        dataset = self.load_dataset(limit=limit)
        if not dataset:
            print("No dataset available. Skipping benchmark.")
            return {}

        rag = RAGMA()
        
        # Check if vector store is empty
        stats = rag.get_stats()
        if stats.get('total_chunks', 0) == 0:
            print("\n⚠️  WARNING: Vector store is empty!")
            print("The FEVER benchmark requires a knowledge base to be populated.")
            print("For best results, ingest Wikipedia articles or a general knowledge corpus.")
            print("The benchmark will proceed but may have low accuracy.\n")

        for i, item in enumerate(dataset):
            claim = item['claim']
            # Normalize label format (handle "NOT ENOUGH INFO" -> "NOT_ENOUGH_INFO")
            raw_label = item.get('label', 'NOT ENOUGH INFO')
            label = raw_label.upper().replace(' ', '_')
            if label == 'NOT_ENOUGH_INFO':
                label = 'NOT_ENOUGH_INFO'
            evidence = item.get('evidence', [])

            # Note: FEVER evidence contains sentence IDs, not actual text
            # The actual evidence text would require a Wikipedia dump
            # For this benchmark, we'll prepare a minimal KB per claim
            # In production, you'd ingest Wikipedia articles beforehand
            
            # Prepare knowledge base for this claim (creates placeholder docs)
            # In a full implementation, you'd fetch actual Wikipedia articles
            self.prepare_knowledge_base(rag, item)
            
            # Query as fact verification
            query = f"Verify this claim: {claim}"
            start_time = time.time()
            try:
                answer, sources = rag.query(query, fact_check=True, top_k=7)
                latency = time.time() - start_time

                # Determine predicted label based on answer
                answer_lower = answer.lower()
                if 'support' in answer_lower or 'true' in answer_lower or 'correct' in answer_lower:
                    predicted_label = 'SUPPORTS'
                elif 'refute' in answer_lower or 'false' in answer_lower or 'incorrect' in answer_lower:
                    predicted_label = 'REFUTES'
                else:
                    predicted_label = 'NOT_ENOUGH_INFO'

                # Use normalized label (already normalized above)
                ground_truth = label

                # Calculate accuracy
                correct = 1 if predicted_label == ground_truth else 0
                self.metrics.results['correct_answers'] += correct
                self.metrics.results['total_queries'] += 1
                self.metrics.results['latency'].append(latency)

                print(f"\n[{i+1}/{len(dataset)}] Claim: {claim[:80]}...")
                print(f"  Predicted: {predicted_label}, Ground Truth: {ground_truth}")
                print(f"  Correct: {correct == 1}")
                if not correct:
                    print(f"  Answer: {answer[:100]}...")
            except Exception as e:
                print(f"  Error processing claim: {e}")
                self.metrics.results['errors'].append(str(e))
                import traceback
                traceback.print_exc()

        summary = self.metrics.get_summary()
        print("\n" + "=" * 60)
        print("FEVER Benchmark Results")
        print("=" * 60)
        for key, value in summary.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

        return summary


if __name__ == "__main__":
    benchmark = FEVERBenchmark()
    results = benchmark.run_benchmark(limit=50)  # Start with 50 for testing

