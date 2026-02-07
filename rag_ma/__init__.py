"""
RAG MA - Retrieval-Augmented Generation Multi-Agent System

A modular middleware for agentic AI that orchestrates autonomous agents
to deliver factual, explainable answers with reduced hallucinations.
"""

from rag_ma.orchestrator import RAGMA
from rag_ma.agents.retriever import RetrieverAgent
from rag_ma.agents.chunk_manager import ChunkManagerAgent
from rag_ma.agents.generator import GenerationAgent

__version__ = "0.1.0"
__all__ = ["RAGMA", "RetrieverAgent", "ChunkManagerAgent", "GenerationAgent"]

