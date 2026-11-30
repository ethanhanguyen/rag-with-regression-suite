"""ragrs — RAG with a regression suite. Retrieval quality is a test, not a vibe."""

from .caching import QueryCache
from .chunking import Chunk, chunk_corpus, chunk_document
from .generation import RAGPipeline
from .retrieval import HybridRetriever

__all__ = ["Chunk", "QueryCache", "RAGPipeline", "HybridRetriever", "chunk_corpus", "chunk_document"]
__version__ = "0.1.0"
