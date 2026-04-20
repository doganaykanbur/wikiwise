"""
WikiTool - Production-Style Local RAG System

A fully local RAG system with hybrid retrieval (semantic + BM25)
and source-grounded answer generation.

Supports Wikipedia and Fandom wikis.
"""

__version__ = "1.0.0"

# Core modules
from .scraper import scrape_any_wiki, is_fandom_url, is_wikipedia_url  # Unified scraper (auto-detects Wikipedia/Fandom)
from .wiki_scraper import scrape_wiki  # Wikipedia-specific
from .fandom_scraper import scrape_fandom  # Fandom-specific
from .chunker import create_chunks
from .vector_store import VectorStore
from .keyword_retriever import KeywordRetriever
from .hybrid_retriever import HybridRetriever
from .answer_generator import AnswerGenerator
from .agentic_rag import (
    agentic_answer,
    analyze_answer_confidence,
    suggest_additional_pages
)

__all__ = [
    'scrape_any_wiki',  # Recommended: auto-detects wiki type
    'is_fandom_url',
    'is_wikipedia_url',
    'scrape_wiki',
    'scrape_fandom',
    'create_chunks',
    'VectorStore',
    'KeywordRetriever',
    'HybridRetriever',
    'AnswerGenerator',
    'agentic_answer',
    'analyze_answer_confidence',
    'suggest_additional_pages',
]
