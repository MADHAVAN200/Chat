# src/__init__.py

# Import main classes and functions for convenient package-level access

from .ingest import extract_text_from_pdf, clean_text, chunk_text
from .keywords import KeywordExtractor
from .embed import Embedder, embed_text_chunks
from .vector_store import FaissVectorStore
from .query import QueryProcessor
from .llm_api import LLMApi

# Optional package version
__version__ = "0.1.0"
