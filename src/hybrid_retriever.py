"""
Hybrid retriever combining semantic and keyword-based search.

Merges results from vector store (semantic) and BM25 (keyword)
with configurable weights for optimal retrieval.
"""

import logging
from typing import List, Dict, Any, Optional
from .vector_store import VectorStore
from .keyword_retriever import KeywordRetriever


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRetrieverError(Exception):
    """Base exception for hybrid retriever errors."""
    pass


class HybridRetriever:
    """
    Hybrid retriever combining semantic and keyword-based search.
    
    Merges results from:
    - Semantic similarity (vector store)
    - Keyword matching (BM25)
    
    Final score = alpha * semantic_score + beta * keyword_score
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        keyword_retriever: KeywordRetriever,
        alpha: float = 0.7,
        beta: float = 0.3
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store: Initialized vector store for semantic search.
            keyword_retriever: Initialized keyword retriever for BM25 search.
            alpha: Weight for semantic score (default: 0.7).
            beta: Weight for keyword score (default: 0.3).
        
        Raises:
            ValueError: If alpha + beta != 1.0 or weights are invalid.
        """
        # Validate weights
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        
        if abs(alpha + beta - 1.0) > 1e-6:
            raise ValueError(f"alpha + beta must equal 1.0, got {alpha + beta}")
        
        self.vector_store = vector_store
        self.keyword_retriever = keyword_retriever
        self.alpha = alpha
        self.beta = beta
        
        logger.info(f"Hybrid retriever initialized (alpha={alpha}, beta={beta})")
    
    def query(
        self,
        text: str,
        top_k: int = 5,
        retrieval_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Query using hybrid retrieval.
        
        Args:
            text: Query text.
            top_k: Number of final results to return.
            retrieval_k: Number of results to retrieve from each retriever.
                        If None, uses top_k * 2 for better coverage.
        
        Returns:
            List of result dictionaries with keys:
                - content: Chunk text content
                - metadata: Chunk metadata (chunk_id, title, section, url)
                - score: Final hybrid score (0-1, higher is better)
                - semantic_score: Semantic similarity score
                - keyword_score: BM25 keyword score
        
        Raises:
            HybridRetrieverError: If query fails.
            ValueError: If parameters are invalid.
        """
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty")
        
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        
        # Use 2x top_k for retrieval to get better coverage
        if retrieval_k is None:
            retrieval_k = top_k * 2
        
        try:
            logger.info(f"Hybrid query: '{text[:50]}...' (top_k={top_k})")
            
            # Retrieve from both sources
            logger.info(f"Retrieving {retrieval_k} results from vector store")
            semantic_results = self.vector_store.query(text, top_k=retrieval_k)
            
            logger.info(f"Retrieving {retrieval_k} results from keyword retriever")
            keyword_results = self.keyword_retriever.query(text, top_k=retrieval_k)
            
            # Merge results by chunk_id
            merged = self._merge_results(semantic_results, keyword_results)
            
            # Compute final scores
            for result in merged:
                semantic_score = result.get('semantic_score', 0.0)
                keyword_score = result.get('keyword_score', 0.0)
                
                final_score = self.alpha * semantic_score + self.beta * keyword_score
                result['score'] = round(final_score, 4)
            
            # Explicitly sort by final score (descending)
            # Never rely on implicit ordering
            merged.sort(key=lambda x: x['score'], reverse=True)
            
            # Deduplicate by content to remove identical chunks from different scrapes
            unique_results = []
            seen_content = set()
            
            for result in merged:
                # Use first 100 chars as hash for speed, or full content for accuracy
                # Full content is safer to avoid collisions
                content_hash = hash(result['content'])
                
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    unique_results.append(result)
            
            logger.info(f"Deduplicated {len(merged)} -> {len(unique_results)} results")
            
            # Return top-k
            results = unique_results[:top_k]
            
            logger.info(f"Hybrid retrieval returned {len(results)} results")
            
            return results
            
        except Exception as e:
            logger.error(f"Hybrid query failed: {e}")
            raise HybridRetrieverError(f"Query failed: {e}") from e
    
    def _merge_results(
        self,
        semantic_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Merge semantic and keyword results by chunk_id.
        
        Args:
            semantic_results: Results from vector store.
            keyword_results: Results from keyword retriever.
        
        Returns:
            Merged results with both scores.
        """
        # Build lookup by chunk_id
        merged_dict = {}
        
        # Add semantic results
        for result in semantic_results:
            chunk_id = result['metadata']['chunk_id']
            merged_dict[chunk_id] = {
                'content': result['content'],
                'metadata': result['metadata'],
                'semantic_score': result['score'],
                'keyword_score': 0.0  # Default if not in keyword results
            }
        
        # Add/update with keyword results
        for result in keyword_results:
            chunk_id = result['metadata']['chunk_id']
            
            if chunk_id in merged_dict:
                # Update keyword score
                merged_dict[chunk_id]['keyword_score'] = result['keyword_score']
            else:
                # Add new entry (only in keyword results)
                merged_dict[chunk_id] = {
                    'content': result['content'],
                    'metadata': result['metadata'],
                    'semantic_score': 0.0,  # Default if not in semantic results
                    'keyword_score': result['keyword_score']
                }
        
        # Convert to list
        merged = list(merged_dict.values())
        
        logger.info(f"Merged {len(semantic_results)} semantic + {len(keyword_results)} keyword = {len(merged)} unique chunks")
        
        return merged
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the hybrid retriever.
        
        Returns:
            Dictionary with retriever statistics.
        """
        vector_stats = self.vector_store.get_collection_stats()
        keyword_stats = self.keyword_retriever.get_stats()
        
        return {
            'alpha': self.alpha,
            'beta': self.beta,
            'vector_store': vector_stats,
            'keyword_retriever': keyword_stats
        }
