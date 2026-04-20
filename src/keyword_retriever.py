"""
BM25 keyword-based retriever for hybrid search.

Provides keyword-based retrieval using BM25 algorithm
to complement semantic vector search.
"""

import logging
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
import numpy as np


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class KeywordRetrieverError(Exception):
    """Base exception for keyword retriever errors."""
    pass


class KeywordRetriever:
    """
    BM25-based keyword retriever for RAG systems.
    
    Provides keyword-based search to complement semantic retrieval.
    Scores are normalized to [0, 1] range for consistency with vector store.
    """
    
    def __init__(self):
        """Initialize keyword retriever."""
        self.bm25 = None
        self.chunks = []
        self.tokenized_corpus = []
        logger.info("Keyword retriever initialized")
    
    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Build BM25 index from chunks.
        
        Args:
            chunks: List of chunks with format:
                {
                    "content": str,
                    "metadata": {
                        "chunk_id": str,
                        "page_title": str,
                        "section_header": str,
                        "source_url": str
                    }
                }
        
        Raises:
            KeywordRetrieverError: If index building fails.
            ValueError: If chunks format is invalid.
        """
        if not chunks:
            logger.warning("No chunks to index")
            self.chunks = []
            self.tokenized_corpus = []
            self.bm25 = None
            return
        
        try:
            # Validate chunks
            for chunk in chunks:
                if 'content' not in chunk:
                    raise ValueError("Chunk missing 'content' field")
                
                # Support both formats: flat and nested metadata
                if 'metadata' in chunk:
                    if 'chunk_id' not in chunk['metadata']:
                        raise ValueError("Chunk missing 'metadata.chunk_id' field")
                elif 'chunk_id' not in chunk:
                    raise ValueError("Chunk missing 'chunk_id' field")
            
            # Store chunks
            self.chunks = chunks
            
            # Tokenize corpus (simple whitespace tokenization)
            self.tokenized_corpus = [
                chunk['content'].lower().split()
                for chunk in chunks
            ]
            
            # Build BM25 index
            logger.info(f"Building BM25 index for {len(chunks)} chunks")
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            logger.info("BM25 index built successfully")
            
        except ValueError as e:
            logger.error(f"Invalid chunk data: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}")
            raise KeywordRetrieverError(f"Index building failed: {e}") from e
    
    def add_chunks(self, new_chunks: List[Dict[str, Any]]) -> None:
        """
        Add new chunks to the keyword retriever and update index.
        
        Args:
            new_chunks: List of new chunks to add.
        """
        if not new_chunks:
            return
            
        logger.info(f"Adding {len(new_chunks)} new chunks to KeywordRetriever")
        
        # Add to existing chunks
        self.chunks.extend(new_chunks)
        
        # Tokenize new chunks
        new_tokenized = [
            chunk['content'].lower().split()
            for chunk in new_chunks
        ]
        self.tokenized_corpus.extend(new_tokenized)
        
        # Rebuild BM25 index with updated corpus
        # Note: BM25Okapi requires rebuilding for new documents
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info(f"Rebuilt BM25 index with {len(self.chunks)} total chunks")

    def query(
        self,
        text: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Query BM25 index for relevant chunks.
        
        Args:
            text: Query text.
            top_k: Number of results to return.
        
        Returns:
            List of result dictionaries with keys:
                - content: Chunk text content
                - metadata: Chunk metadata (chunk_id, title, section, url)
                - keyword_score: BM25 score normalized to [0, 1]
        
        Raises:
            KeywordRetrieverError: If query fails.
            ValueError: If parameters are invalid.
        """
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty")
        
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        
        if self.bm25 is None or not self.chunks:
            logger.warning("BM25 index is empty, returning no results")
            return []
        
        try:
            # Tokenize query
            tokenized_query = text.lower().split()
            
            # Get BM25 scores
            logger.info(f"Querying BM25 for: '{text[:50]}...' (top_k={top_k})")
            scores = self.bm25.get_scores(tokenized_query)
            
            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            # Normalize scores to [0, 1] range
            max_score = scores.max() if len(scores) > 0 else 1.0
            min_score = scores.min() if len(scores) > 0 else 0.0
            score_range = max_score - min_score
            
            # Build results
            results = []
            for idx in top_indices:
                raw_score = scores[idx]
                
                # Normalize to [0, 1]
                if score_range > 0:
                    normalized_score = (raw_score - min_score) / score_range
                else:
                    # All scores are the same
                    normalized_score = 1.0 if raw_score > 0 else 0.0
                
                # Handle both formats: flat and nested metadata
                chunk = self.chunks[idx]
                if 'metadata' in chunk:
                    # Nested format
                    metadata = chunk['metadata'].copy()
                else:
                    # Flat format - build metadata from top-level fields
                    metadata = {
                        'chunk_id': chunk['chunk_id'],
                        'page_title': chunk.get('page_title', ''),
                        'section_header': chunk.get('section_header', ''),
                        'source_url': chunk.get('source_url', '')
                    }
                
                results.append({
                    'content': chunk['content'],
                    'metadata': metadata,
                    'keyword_score': round(normalized_score, 4)
                })
            
            # Explicitly sort by keyword_score (descending)
            # Don't rely on argsort order
            results.sort(key=lambda x: x['keyword_score'], reverse=True)
            
            logger.info(f"Found {len(results)} keyword results")
            return results
            
        except Exception as e:
            logger.error(f"Keyword query failed: {e}")
            raise KeywordRetrieverError(f"Query failed: {e}") from e
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the keyword index.
        
        Returns:
            Dictionary with index statistics.
        """
        return {
            'total_chunks': len(self.chunks),
            'is_indexed': self.bm25 is not None,
            'avg_tokens_per_chunk': np.mean([len(tokens) for tokens in self.tokenized_corpus]) if self.tokenized_corpus else 0
        }
