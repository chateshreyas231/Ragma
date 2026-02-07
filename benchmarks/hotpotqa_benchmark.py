"""
HotpotQA benchmark with HuggingFace dataset integration.
Enhanced for multi-hop reasoning and hallucination reduction.
"""
import sys
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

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
from rag_ma.utils.chunking import HotpotQAChunker
from rag_ma.config import ChunkingConfig
from rag_ma.vector_store.interface import DocumentChunk


class HotpotQABenchmark:
    """Enhanced HotpotQA benchmark with multi-hop reasoning support."""

    def __init__(self, data_path: str = "data/hotpotqa"):
        self.data_path = Path(data_path)
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.metrics = BenchmarkMetrics()

    def load_huggingface_dataset(self, split: str = "validation", limit: int = None):
        """Load HotpotQA dataset from HuggingFace.
        
        Args:
            split: Dataset split ('train', 'validation', 'test')
            limit: Maximum number of samples to load (None for all)
            
        Returns:
            List of question-answer pairs with context
        """
        if not DATASETS_AVAILABLE:
            print("Error: datasets library required. Install with: pip install datasets")
            return []
        
        try:
            print(f"Loading HotpotQA {split} dataset from HuggingFace...")
            # Load the fullwiki version for multi-hop questions
            dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
            
            if limit:
                dataset = dataset.select(range(min(limit, len(dataset))))
            
            print(f"Loaded {len(dataset)} questions")
            return dataset
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Make sure you're logged in: huggingface-cli login")
            return []

    def prepare_knowledge_base(self, rag: RAGMA, question_data: Dict):
        """Enhanced KB preparation with better chunking for HotpotQA.
        
        HotpotQA from HuggingFace provides context as a dict with parallel lists:
        - 'title': List[str] - document titles
        - 'sentences': List[List[str]] - sentences for each document
        We use HotpotQAChunker for optimal multi-hop reasoning chunks.
        """
        context = question_data.get('context', {})
        supporting_facts = question_data.get('supporting_facts', {})
        
        # Handle context structure: dict with 'title' and 'sentences' lists
        doc_chunks = {}
        if isinstance(context, dict):
            titles = context.get('title', [])
            sentences_list = context.get('sentences', [])
            # Zip titles and sentences together
            for title, sentences in zip(titles, sentences_list):
                if title and sentences:
                    doc_chunks[title] = sentences
        elif isinstance(context, list):
            # Fallback for old format: list of dicts or tuples
            for ctx_item in context:
                if isinstance(ctx_item, dict):
                    title = ctx_item.get('title', '')
                    sentences = ctx_item.get('sentences', [])
                    if title and sentences:
                        if title not in doc_chunks:
                            doc_chunks[title] = []
                        doc_chunks[title].extend(sentences)
                elif isinstance(ctx_item, (list, tuple)) and len(ctx_item) == 2:
                    title, sentence = ctx_item
                    if title not in doc_chunks:
                        doc_chunks[title] = []
                    doc_chunks[title].append(sentence)
        
        # Create supporting facts map: title -> set of sentence indices
        # Supporting facts is a dict with 'title' and 'sent_id' lists
        supporting_map = {}
        if isinstance(supporting_facts, dict):
            fact_titles = supporting_facts.get('title', [])
            fact_indices = supporting_facts.get('sent_id', [])
            # Zip titles and indices together
            for fact_title, fact_idx in zip(fact_titles, fact_indices):
                if fact_title and fact_idx >= 0:
                    if fact_title not in supporting_map:
                        supporting_map[fact_title] = set()
                    supporting_map[fact_title].add(fact_idx)
        elif isinstance(supporting_facts, list):
            # Fallback for old format: list of dicts or tuples
            for fact in supporting_facts:
                if isinstance(fact, dict):
                    fact_title = fact.get('title', '')
                    fact_idx = fact.get('sent_idx', -1)
                    if fact_title and fact_idx >= 0:
                        if fact_title not in supporting_map:
                            supporting_map[fact_title] = set()
                        supporting_map[fact_title].add(fact_idx)
                elif isinstance(fact, (list, tuple)) and len(fact) == 2:
                    fact_title, fact_idx = fact
                    if fact_title not in supporting_map:
                        supporting_map[fact_title] = set()
                    supporting_map[fact_title].add(fact_idx)
        
        # Initialize HotpotQA chunker with optimized settings for multi-hop reasoning
        chunking_config = ChunkingConfig(chunk_size=600, chunk_overlap=150)
        hotpot_chunker = HotpotQAChunker(chunking_config, use_semantic_chunking=True)
        
        # Ingest each document with enhanced chunking
        all_chunks = []
        for title, sentences in doc_chunks.items():
            doc_id = f"hotpot_{title}"
            
            # Get supporting sentence indices for this document
            supporting_indices = supporting_map.get(title, set())
            
            # Use HotpotQA chunker to create optimal chunks
            chunk_data = hotpot_chunker.chunk_hotpotqa_document(
                title=title,
                sentences=sentences,
                supporting_sentences=supporting_indices
            )
            
            # Create DocumentChunk objects and get embeddings
            chunks = []
            chunk_texts = []
            for i, chunk_info in enumerate(chunk_data):
                chunk = DocumentChunk(
                    content=chunk_info['text'],  # Changed from 'text' to 'content'
                    chunk_id=f"{doc_id}_chunk_{i}",
                    document_id=doc_id,
                    chunk_index=i,
                    metadata=chunk_info['metadata']
                )
                chunks.append(chunk)
                chunk_texts.append(chunk_info['text'])
            
            # Get embeddings for all chunks
            embeddings = rag.embedding_provider.embed_batch(chunk_texts)
            
            # Add chunks to vector store
            rag.vector_store.add_chunks(chunks, embeddings)
            all_chunks.extend(chunks)
        
        return all_chunks

    def run_benchmark(self, split: str = "validation", limit: int = 10, 
                     use_enhanced_retrieval: bool = True):
        """Run HotpotQA benchmark.
        
        Args:
            split: Dataset split to use
            limit: Number of questions to evaluate
            use_enhanced_retrieval: Use enhanced multi-hop retrieval
            
        Returns:
            Dictionary with benchmark results
        """
        print("=" * 60)
        print("HotpotQA Benchmark (Enhanced)")
        print("=" * 60)
        
        # Load dataset
        dataset = self.load_huggingface_dataset(split=split, limit=limit)
        if not dataset:
            return None
        
        # Initialize RAG MA
        rag = RAGMA()
        
        results = {
            'total_questions': 0,
            'correct_answers': 0,
            'exact_matches': 0,
            'f1_scores': [],
            'retrieval_recall': [],
            'latency': [],
            'errors': []
        }
        
        print(f"\nEvaluating on {len(dataset)} questions\n")
        
        for idx, item in enumerate(dataset, 1):
            try:
                question = item.get('question', '')
                answer = item.get('answer', '')
                question_type = item.get('type', 'UNKNOWN')
                
                print(f"[{idx}/{len(dataset)}] {question_type}: {question}")
                
                # Prepare knowledge base for this question
                self.prepare_knowledge_base(rag, item)
                
                # Query with enhanced retrieval for HotpotQA
                # Use multi-hop retrieval and higher top_k for better coverage
                question_type = item.get('type', 'UNKNOWN')
                is_multi_hop = question_type in ['bridge', 'comparison']
                
                start_time = time.time()
                # Use higher top_k for multi-hop questions
                top_k = 10 if is_multi_hop else 7
                chunks = rag.retriever.retrieve(question, top_k=top_k, multi_hop=is_multi_hop)
                predicted_answer, sources = rag.generator.generate(
                    question, chunks, strict_mode=True, multi_hop=is_multi_hop
                )
                latency = time.time() - start_time
                
                # Calculate metrics
                self.metrics.add_result(predicted_answer, answer, sources, latency)
                
                # Calculate retrieval recall (if supporting facts available)
                supporting_facts = item.get('supporting_facts', [])
                if supporting_facts:
                    # Extract document titles from supporting facts
                    gold_titles = set()
                    for fact in supporting_facts:
                        if isinstance(fact, dict):
                            gold_titles.add(fact.get('title', ''))
                        elif isinstance(fact, (list, tuple)) and len(fact) >= 1:
                            gold_titles.add(fact[0])
                    
                    # Get retrieved document titles
                    retrieved_titles = set()
                    for source in sources:
                        title = source.metadata.get('title', '')
                        if title:
                            retrieved_titles.add(title)
                    
                    if gold_titles:
                        recall = len(retrieved_titles & gold_titles) / len(gold_titles)
                        results['retrieval_recall'].append(recall)
                
                results['total_questions'] += 1
                results['latency'].append(latency)
                
                # Check exact match
                if predicted_answer.strip().lower() == answer.strip().lower():
                    results['exact_matches'] += 1
                    results['correct_answers'] += 1
                    print(f"✓ Correct (exact match)")
                else:
                    # Calculate F1
                    f1 = self.metrics.calculate_f1(predicted_answer, answer)
                    results['f1_scores'].append(f1)
                    if f1 > 0.8:  # High F1 threshold
                        results['correct_answers'] += 1
                        print(f"✓ Correct (F1: {f1:.2f})")
                    else:
                        print(f"✗ Incorrect (F1: {f1:.2f})")
                        print(f"  Expected: {answer}")
                        print(f"  Got: {predicted_answer}")
                
                # Cleanup - delete all chunks for documents in this question
                context = item.get('context', [])
                for ctx_item in context:
                    if isinstance(ctx_item, dict):
                        title = ctx_item.get('title', '')
                    elif isinstance(ctx_item, (list, tuple)) and len(ctx_item) >= 1:
                        title = ctx_item[0]
                    else:
                        continue
                    
                    doc_id = f"hotpot_{title}"
                    try:
                        rag.chunk_manager.delete_document(doc_id)
                    except:
                        pass
                
            except Exception as e:
                error_msg = f"Error processing question {idx}: {str(e)}"
                print(f"✗ {error_msg}")
                results['errors'].append(error_msg)
                import traceback
                traceback.print_exc()
        
        # Calculate summary statistics
        summary = self.metrics.get_summary()
        results.update(summary)
        
        # Print summary
        print("\n" + "=" * 60)
        print("Benchmark Results Summary")
        print("=" * 60)
        print(f"Total Questions: {results['total_questions']}")
        print(f"Correct Answers: {results['correct_answers']}")
        print(f"Accuracy: {results['correct_answers'] / max(results['total_questions'], 1) * 100:.2f}%")
        print(f"Exact Matches: {results['exact_matches']}")
        print(f"Exact Match Rate: {results['exact_matches'] / max(results['total_questions'], 1) * 100:.2f}%")
        if results['f1_scores']:
            avg_f1 = sum(results['f1_scores']) / len(results['f1_scores'])
            print(f"Average F1: {avg_f1:.3f}")
        if results['retrieval_recall']:
            avg_recall = sum(results['retrieval_recall']) / len(results['retrieval_recall'])
            print(f"Average Retrieval Recall: {avg_recall:.3f}")
        if results['latency']:
            avg_latency = sum(results['latency']) / len(results['latency'])
            print(f"Average Latency: {avg_latency:.2f}s")
        if results['errors']:
            print(f"Errors: {len(results['errors'])}")
        
        return results


if __name__ == "__main__":
    benchmark = HotpotQABenchmark()
    results = benchmark.run_benchmark(split="validation", limit=10)
