# Contributing to RAG MA

Thank you for your interest in contributing to RAG MA! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/rag-ma.git`
3. Create a branch: `git checkout -b feature/your-feature-name`
4. Install dependencies: `poetry install` or `pip install -r requirements.txt`

## Development Setup

1. Set up environment variables (copy `.env.example` to `.env` and fill in values)
2. Run tests: `pytest`
3. Check code style: `black .` and `ruff check .`

## Code Style

- Follow PEP 8 style guidelines
- Use type hints where possible
- Write docstrings for all public functions and classes
- Keep functions focused and modular
- Maximum line length: 100 characters

## Testing

- Write tests for new features
- Ensure all tests pass: `pytest`
- Aim for good test coverage
- Test both success and failure cases

## Pull Request Process

1. Update documentation if needed
2. Add tests for new functionality
3. Ensure all tests pass and code is properly formatted
4. Update CHANGELOG.md with your changes
5. Submit a pull request with a clear description

## Areas for Contribution

- New agent implementations
- Additional vector store backends
- Improved chunking strategies
- Evaluation metrics and benchmarks
- Documentation improvements
- Bug fixes and performance optimizations

## Questions?

Open an issue or start a discussion in the GitHub Discussions forum.

Thank you for contributing!

