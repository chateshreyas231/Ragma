#!/usr/bin/env python3
"""Verification script to check RAG MA setup."""

import sys
import os


def check_python_version():
    """Check Python version."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("ERROR: Python 3.9+ required. Current version:", sys.version)
        return False
    print(f"OK: Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def check_imports():
    """Check if required packages can be imported."""
    required_packages = [
        ("openai", "OpenAI"),
        ("chromadb", "ChromaDB"),
        ("pydantic", "Pydantic"),
        ("dotenv", "python-dotenv"),
    ]

    missing = []
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"OK: {name} installed")
        except ImportError:
            print(f"ERROR: {name} not installed. Run: pip install {package}")
            missing.append(package)

    return len(missing) == 0


def check_rag_ma_imports():
    """Check if RAG MA modules can be imported."""
    try:
        from rag_ma import RAGMA
        from rag_ma.agents import RetrieverAgent, ChunkManagerAgent, GenerationAgent
        from rag_ma.vector_store import VectorStore, DocumentChunk
        print("OK: RAG MA modules importable")
        return True
    except ImportError as e:
        print(f"ERROR: RAG MA import failed: {e}")
        print("   Make sure you're in the project root and dependencies are installed")
        return False


def check_env_file():
    """Check if .env file exists."""
    if os.path.exists(".env"):
        print("OK: .env file found")
        return True
    else:
        print("WARNING: .env file not found. Copy env.example to .env and configure it")
        return False


def check_openai_key():
    """Check if OpenAI API key is set."""
    key = os.getenv("OPENAI_API_KEY")
    if key:
        if key.startswith("sk-"):
            print("OK: OpenAI API key found in environment")
            return True
        else:
            print("WARNING: OpenAI API key found but doesn't look valid (should start with 'sk-')")
            return False
    else:
        print("WARNING: OPENAI_API_KEY not set in environment")
        return False


def main():
    """Run all checks."""
    print("=" * 60)
    print("RAG MA Setup Verification")
    print("=" * 60)
    print()

    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_imports),
        ("RAG MA Modules", check_rag_ma_imports),
        ("Environment File", check_env_file),
        ("OpenAI API Key", check_openai_key),
    ]

    results = []
    for name, check_func in checks:
        print(f"\n{name}:")
        result = check_func()
        results.append(result)

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} checks passed")

    if passed == total:
        print("OK: All checks passed! RAG MA is ready to use.")
        return 0
    else:
        print("WARNING: Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

