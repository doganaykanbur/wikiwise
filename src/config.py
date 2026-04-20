"""
Configuration module for the RAG system.

This module centralizes all configuration settings for embeddings,
vector database, and other system parameters.
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class EmbeddingConfig:
    """Configuration for embedding model."""
    
    # Model name for sentence-transformers
    model_name: str = "all-MiniLM-L6-v2"
    
    # Device to use for embeddings ('cpu', 'cuda', 'mps')
    device: Optional[str] = None
    
    # Batch size for embedding generation
    batch_size: int = 32
    
    # Normalize embeddings to unit length
    normalize_embeddings: bool = True
    
    @classmethod
    def from_env(cls) -> 'EmbeddingConfig':
        """Create config from environment variables."""
        return cls(
            model_name=os.getenv('EMBEDDING_MODEL', cls.model_name),
            device=os.getenv('EMBEDDING_DEVICE'),
            batch_size=int(os.getenv('EMBEDDING_BATCH_SIZE', cls.batch_size)),
            normalize_embeddings=os.getenv('NORMALIZE_EMBEDDINGS', 'true').lower() == 'true'
        )


@dataclass
class ChromaDBConfig:
    """Configuration for ChromaDB vector store."""
    
    # Collection name in ChromaDB
    collection_name: str = "wiki_rag_chunks"
    
    # Persistent directory for ChromaDB (None = in-memory)
    persist_directory: Optional[str] = "./chroma_db"
    
    # Distance metric ('cosine', 'l2', 'ip')
    distance_metric: str = "cosine"
    
    # Whether to reset collection on initialization
    reset_on_init: bool = False
    
    @classmethod
    def from_env(cls) -> 'ChromaDBConfig':
        """Create config from environment variables."""
        return cls(
            collection_name=os.getenv('CHROMA_COLLECTION', cls.collection_name),
            persist_directory=os.getenv('CHROMA_PERSIST_DIR', cls.persist_directory),
            distance_metric=os.getenv('CHROMA_DISTANCE_METRIC', cls.distance_metric),
            reset_on_init=os.getenv('CHROMA_RESET', 'false').lower() == 'true'
        )


@dataclass
class VectorStoreConfig:
    """Combined configuration for vector store."""
    
    embedding: EmbeddingConfig
    chromadb: ChromaDBConfig
    
    @classmethod
    def from_env(cls) -> 'VectorStoreConfig':
        """Create config from environment variables."""
        return cls(
            embedding=EmbeddingConfig.from_env(),
            chromadb=ChromaDBConfig.from_env()
        )
    
    @classmethod
    def default(cls) -> 'VectorStoreConfig':
        """Create default configuration."""
        return cls(
            embedding=EmbeddingConfig(),
            chromadb=ChromaDBConfig()
        )


# Default configuration instance
DEFAULT_CONFIG = VectorStoreConfig.default()
