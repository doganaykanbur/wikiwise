"""
Context builder for RAG answer generation.

Selects and formats retrieved chunks into a clean context string
for LLM consumption.
"""

from typing import List, Dict, Any, Tuple
from .llm_config import ContextBuilderConfig, DEFAULT_ANSWER_CONFIG


class ContextBuilder:
    """
    Builds context from retrieved chunks for LLM answer generation.
    
    Responsibilities:
    - Select top-k chunks based on score
    - Filter by minimum score threshold
    - Concatenate chunks with clear delimiters
    - Preserve source information for citations
    """
    
    def __init__(self, config: ContextBuilderConfig = None):
        """
        Initialize context builder.
        
        Args:
            config: Configuration object. If None, uses default.
        """
        self.config = config or DEFAULT_ANSWER_CONFIG.context_builder
    
    def build_context(
        self,
        chunks: List[Dict[str, Any]]
    ) -> Tuple[str, List[Dict[str, str]]]:
        """
        Build context string and extract sources from chunks.
        
        Args:
            chunks: List of retrieved chunks with format:
                {
                    "content": str,
                    "metadata": {
                        "chunk_id": str,
                        "page_title": str,
                        "section_header": str,
                        "source_url": str
                    },
                    "score": float
                }
        
        Returns:
            Tuple of (context_string, sources_list)
            - context_string: Formatted context for LLM
            - sources_list: List of unique sources with metadata
        
        Raises:
            ValueError: If chunks format is invalid.
        """
        if not chunks:
            return "", []
        
        # Validate chunk format
        for chunk in chunks:
            if 'content' not in chunk:
                raise ValueError("Chunk missing 'content' field")
            if 'metadata' not in chunk:
                raise ValueError("Chunk missing 'metadata' field")
            if 'score' not in chunk:
                raise ValueError("Chunk missing 'score' field")
        
        # Filter by score threshold
        filtered_chunks = [
            chunk for chunk in chunks
            if chunk['score'] >= self.config.min_score
        ]
        
        if len(filtered_chunks) < len(chunks):
            import logging
            logging.getLogger(__name__).info(
                f"Filtered {len(chunks) - len(filtered_chunks)} chunks below score {self.config.min_score}"
            )
        
        # Select top-k chunks
        selected_chunks = filtered_chunks[:self.config.top_k]
        
        if not selected_chunks:
            return "", []
        
        # Build context string
        context_parts = []
        for i, chunk in enumerate(selected_chunks, 1):
            metadata = chunk['metadata']
            content = chunk['content']
            
            # Format chunk with metadata
            if self.config.include_scores:
                chunk_header = (
                    f"[Source {i}] {metadata.get('page_title', 'Unknown')} - "
                    f"{metadata.get('section_header', 'Unknown')} "
                    f"(Relevance: {chunk['score']:.2f})"
                )
            else:
                chunk_header = (
                    f"[Source {i}] {metadata.get('page_title', 'Unknown')} - "
                    f"{metadata.get('section_header', 'Unknown')}"
                )
            
            chunk_text = f"{chunk_header}\n{content}"
            context_parts.append(chunk_text)
        
        context_string = self.config.chunk_delimiter.join(context_parts)
        
        # Extract unique sources
        sources = self._extract_sources(selected_chunks)
        
        return context_string, sources
    
    def _extract_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """
        Extract unique sources from chunks.
        
        Args:
            chunks: List of chunks.
        
        Returns:
            List of unique source dictionaries.
        """
        seen_sources = set()
        sources = []
        
        for chunk in chunks:
            metadata = chunk['metadata']
            
            # Create source identifier (page_title + section)
            source_id = (
                metadata.get('page_title', ''),
                metadata.get('section_header', ''),
                metadata.get('source_url', '')
            )
            
            if source_id not in seen_sources:
                seen_sources.add(source_id)
                sources.append({
                    'page_title': metadata.get('page_title', 'Unknown'),
                    'section_header': metadata.get('section_header', 'Unknown'),
                    'source_url': metadata.get('source_url', '')
                })
        
        return sources
    
    def has_sufficient_context(self, chunks: List[Dict[str, Any]]) -> bool:
        """
        Check if there are enough high-quality chunks to answer.
        
        Args:
            chunks: List of retrieved chunks.
        
        Returns:
            True if context is sufficient, False otherwise.
        """
        if not chunks:
            return False
        
        # Filter by score threshold
        high_quality_chunks = [
            chunk for chunk in chunks
            if chunk['score'] >= self.config.min_score
        ]
        
        # Need at least 1 high-quality chunk
        return len(high_quality_chunks) >= 1
