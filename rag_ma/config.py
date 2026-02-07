"""Configuration management for RAG MA."""

import os
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class OpenAIConfig(BaseModel):
    """OpenAI API configuration."""

    api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4"))
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
    )


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""

    store_type: str = Field(default_factory=lambda: os.getenv("VECTOR_STORE_TYPE", "chroma"))
    chroma_persist_dir: str = Field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    )


class ChunkingConfig(BaseModel):
    """Chunking configuration."""

    chunk_size: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500")))
    chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "100")))


class RetrievalConfig(BaseModel):
    """Retrieval configuration."""

    top_k: int = Field(default_factory=lambda: int(os.getenv("TOP_K", "5")))


class LocalModelConfig(BaseModel):
    """Local model configuration (Ollama and local embeddings)."""

    use_local: bool = Field(default_factory=lambda: os.getenv("USE_LOCAL_MODEL", "false").lower() == "true")
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama2"))
    # Local embedding configuration
    use_local_embeddings: bool = Field(
        default_factory=lambda: os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"
    )
    local_embedding_model: str = Field(
        default_factory=lambda: os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )


class GroqConfig(BaseModel):
    """Groq API configuration (free tier, very fast)."""

    api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    model: str = Field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile"))
    use_groq: bool = Field(default_factory=lambda: os.getenv("USE_GROQ", "false").lower() == "true")


class GeminiConfig(BaseModel):
    """Google Gemini API configuration (free tier)."""

    api_key: str = Field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-pro"))
    use_gemini: bool = Field(default_factory=lambda: os.getenv("USE_GEMINI", "false").lower() == "true")


class HuggingFaceConfig(BaseModel):
    """HuggingFace Inference API configuration (free tier)."""

    api_key: str = Field(default_factory=lambda: os.getenv("HF_API_KEY", ""))
    model: str = Field(default_factory=lambda: os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.2"))
    use_huggingface: bool = Field(default_factory=lambda: os.getenv("USE_HUGGINGFACE", "false").lower() == "true")


class RAGMAConfig(BaseModel):
    """Main configuration for RAG MA."""

    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    local_model: LocalModelConfig = Field(default_factory=LocalModelConfig)
    groq: GroqConfig = Field(default_factory=GroqConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    huggingface: HuggingFaceConfig = Field(default_factory=HuggingFaceConfig)
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))


def get_config() -> RAGMAConfig:
    """Get the RAG MA configuration."""
    return RAGMAConfig()

