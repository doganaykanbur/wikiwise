"""
Production-quality vector store for RAG retrieval.

This module provides a vector store implementation using ChromaDB
and sentence-transformers for semantic search over Wikipedia chunks.
"""

import logging
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from .config import VectorStoreConfig, DEFAULT_CONFIG


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Base exception for vector store errors."""
    pass


class VectorStore:
    """
    Production-quality vector store for RAG retrieval.
    
    Uses ChromaDB for vector storage and sentence-transformers for embeddings.
    Designed to be modular, production-ready, and backend-service friendly.
    
    Example:
        >>> from vector_store import VectorStore
        >>> store = VectorStore()
        >>> chunks = [{"chunk_id": "1", "content": "...", ...}]
        >>> store.add_chunks(chunks)
        >>> results = store.query("What is AI?", top_k=5)
    """
    
    def __init__(self, config: Optional[VectorStoreConfig] = None):
        """
        Initialize the vector store.
        
        Args:
            config: Configuration object. If None, uses DEFAULT_CONFIG.
        
        Raises:
            VectorStoreError: If initialization fails.
        """
        self.config = config or DEFAULT_CONFIG
        
        try:
            # Initialize embedding model
            logger.info(f"Loading embedding model: {self.config.embedding.model_name}")
            self.embedding_model = SentenceTransformer(
                self.config.embedding.model_name,
                device=self.config.embedding.device
            )
            logger.info("Embedding model loaded successfully")
            
            # Initialize ChromaDB client
            logger.info("Initializing ChromaDB client")
            chroma_settings = Settings()
            
            if self.config.chromadb.persist_directory:
                chroma_settings.persist_directory = self.config.chromadb.persist_directory
                chroma_settings.is_persistent = True
                self.client = chromadb.PersistentClient(
                    path=self.config.chromadb.persist_directory,
                    settings=chroma_settings
                )
            else:
                self.client = chromadb.Client(settings=chroma_settings)
            
            # Get or create collection
            if self.config.chromadb.reset_on_init:
                try:
                    self.client.delete_collection(self.config.chromadb.collection_name)
                    logger.info(f"Deleted existing collection: {self.config.chromadb.collection_name}")
                except Exception:
                    pass  # Collection doesn't exist
            
            self.collection = self.client.get_or_create_collection(
                name=self.config.chromadb.collection_name,
                metadata={"hnsw:space": self.config.chromadb.distance_metric}
            )
            logger.info(f"Collection ready: {self.config.chromadb.collection_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise VectorStoreError(f"Initialization failed: {e}") from e
    
    def _generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed.
        
        Returns:
            List of embedding vectors.
        
        Raises:
            VectorStoreError: If embedding generation fails.
        """
        try:
            embeddings = self.embedding_model.encode(
                texts,
                batch_size=self.config.embedding.batch_size,
                normalize_embeddings=self.config.embedding.normalize_embeddings,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise VectorStoreError(f"Embedding generation failed: {e}") from e
    
    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Add semantic chunks to the vector store.
        
        Args:
            chunks: List of chunk dictionaries with keys:
                - chunk_id: Unique identifier
                - content: Text content to embed
                - page_title: Wikipedia page title
                - section_header: Section name
                - source_url: Source URL
                - word_count: Number of words (optional)
        
        Raises:
            VectorStoreError: If adding chunks fails.
            ValueError: If chunks are invalid.
        """
        if not chunks:
            logger.warning("No chunks to add")
            return
        
        try:
            # Validate chunks
            for chunk in chunks:
                if 'chunk_id' not in chunk:
                    raise ValueError("Chunk missing 'chunk_id'")
                if 'content' not in chunk:
                    raise ValueError(f"Chunk {chunk.get('chunk_id')} missing 'content'")
            
            # Extract data
            ids = [chunk['chunk_id'] for chunk in chunks]
            contents = [chunk['content'] for chunk in chunks]
            
            # Prepare metadata (exclude content)
            metadatas = []
            for chunk in chunks:
                metadata = {
                    'chunk_id': chunk.get('chunk_id', ''),
                    'page_title': chunk.get('page_title', ''),
                    'section_header': chunk.get('section_header', ''),
                    'source_url': chunk.get('source_url', ''),
                }
                if 'word_count' in chunk:
                    metadata['word_count'] = chunk['word_count']
                # Forward any extra string metadata (e.g., season, chunk_type)
                for key in ('season', 'chunk_type'):
                    if key in chunk:
                        metadata[key] = str(chunk[key])
                metadatas.append(metadata)
            
            # Generate embeddings
            logger.info(f"Generating embeddings for {len(chunks)} chunks")
            embeddings = self._generate_embeddings(contents)
            
            # Add to ChromaDB
            logger.info(f"Adding {len(chunks)} chunks to collection")
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=contents,
                metadatas=metadatas
            )
            logger.info(f"Successfully added {len(chunks)} chunks")
            
        except ValueError as e:
            logger.error(f"Invalid chunk data: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to add chunks: {e}")
            raise VectorStoreError(f"Adding chunks failed: {e}") from e
    
    def query(
        self,
        text: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Query the vector store for similar chunks.
        
        Args:
            text: Query text.
            top_k: Number of results to return.
            filter_metadata: Optional metadata filters (e.g., {"page_title": "AI"}).
        
        Returns:
            List of result dictionaries with keys:
                - content: Chunk text content
                - metadata: Chunk metadata (chunk_id, title, section, url, etc.)
                - score: Similarity score (0-1, higher is better)
        
        Raises:
            VectorStoreError: If query fails.
            ValueError: If parameters are invalid.
        """
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty")
        
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        
        try:
            # Generate query embedding
            logger.info(f"Querying for: '{text[:50]}...' (top_k={top_k})")
            query_embedding = self._generate_embeddings([text])[0]
            
            # Query ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = []
            
            # ChromaDB returns results in lists
            ids = results['ids'][0] if results['ids'] else []
            documents = results['documents'][0] if results['documents'] else []
            metadatas = results['metadatas'][0] if results['metadatas'] else []
            distances = results['distances'][0] if results['distances'] else []
            
            for i in range(len(ids)):
                # Convert distance to similarity score
                # For cosine distance: similarity = 1 - distance
                # Distance is already in [0, 2] range for cosine
                score = 1.0 - (distances[i] / 2.0) if distances else 0.0
                
                # Add chunk_id to metadata
                metadata = metadatas[i].copy() if metadatas else {}
                metadata['chunk_id'] = ids[i]
                
                formatted_results.append({
                    'content': documents[i],
                    'metadata': metadata,
                    'score': round(score, 4)
                })
            
            # Explicitly sort by score (descending) for guaranteed ordering
            # Don't rely on implicit DB behavior - versions/backends may change
            formatted_results.sort(key=lambda x: x['score'], reverse=True)
            
            logger.info(f"Found {len(formatted_results)} results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise VectorStoreError(f"Query failed: {e}") from e
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store collection.
        
        Returns:
            Dictionary with collection statistics.
        """
        try:
            count = self.collection.count()
            return {
                'collection_name': self.config.chromadb.collection_name,
                'total_chunks': count,
                'embedding_model': self.config.embedding.model_name,
                'distance_metric': self.config.chromadb.distance_metric
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            raise VectorStoreError(f"Failed to get stats: {e}") from e
    
    def delete_chunks(self, chunk_ids: List[str]) -> None:
        """
        Delete chunks from the vector store.
        
        Args:
            chunk_ids: List of chunk IDs to delete.
        
        Raises:
            VectorStoreError: If deletion fails.
        """
        if not chunk_ids:
            logger.warning("No chunk IDs to delete")
            return
        
        try:
            logger.info(f"Deleting {len(chunk_ids)} chunks")
            self.collection.delete(ids=chunk_ids)
            logger.info(f"Successfully deleted {len(chunk_ids)} chunks")
        except Exception as e:
            logger.error(f"Failed to delete chunks: {e}")
            raise VectorStoreError(f"Deletion failed: {e}") from e
    
    def reset_collection(self) -> None:
        """
        Reset the collection (delete all chunks).
        
        Raises:
            VectorStoreError: If reset fails.
        """
        try:
            logger.warning(f"Resetting collection: {self.config.chromadb.collection_name}")
            self.client.delete_collection(self.config.chromadb.collection_name)
            self.collection = self.client.create_collection(
                name=self.config.chromadb.collection_name,
                metadata={"hnsw:space": self.config.chromadb.distance_metric}
            )
            logger.info("Collection reset successfully")
        except Exception as e:
            logger.error(f"Failed to reset collection: {e}")
            raise VectorStoreError(f"Reset failed: {e}") from e
