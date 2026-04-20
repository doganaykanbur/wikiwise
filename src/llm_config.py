"""
Configuration for LLM answer generation.

Centralizes all settings for Ollama client, context building,
and prompt templates.
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class OllamaConfig:
    """Configuration for Ollama LLM client."""
    
    # Base URL for Ollama API
    base_url: str = "http://localhost:11434"
    
    # Model name
    model: str = "mistral"
    
    # Request timeout in seconds
    timeout: int = 60
    
    # Temperature (0.0 = deterministic, 1.0 = creative)
    temperature: float = 0.0
    
    # Max tokens to generate
    max_tokens: int = 300
    
    @classmethod
    def from_env(cls) -> 'OllamaConfig':
        """Create config from environment variables."""
        return cls(
            base_url=os.getenv('OLLAMA_BASE_URL', cls.base_url),
            model=os.getenv('OLLAMA_MODEL', cls.model),
            timeout=int(os.getenv('OLLAMA_TIMEOUT', cls.timeout)),
            temperature=float(os.getenv('OLLAMA_TEMPERATURE', cls.temperature)),
            max_tokens=int(os.getenv('OLLAMA_MAX_TOKENS', cls.max_tokens))
        )


@dataclass
class ContextBuilderConfig:
    """Configuration for context builder."""
    
    # Number of top chunks to use
    top_k: int = 15  # Increased from 5 to allow more context
    
    # Delimiter between chunks
    chunk_delimiter: str = "\n\n---\n\n"
    
    # Minimum score threshold (0-1)
    min_score: float = 0.3  # Lowered from 0.5 to includes more potential matches
    
    # Include scores in context
    include_scores: bool = False
    
    @classmethod
    def from_env(cls) -> 'ContextBuilderConfig':
        """Create config from environment variables."""
        return cls(
            top_k=int(os.getenv('CONTEXT_TOP_K', cls.top_k)),
            chunk_delimiter=os.getenv('CONTEXT_DELIMITER', cls.chunk_delimiter),
            min_score=float(os.getenv('CONTEXT_MIN_SCORE', cls.min_score)),
            include_scores=os.getenv('CONTEXT_INCLUDE_SCORES', 'false').lower() == 'true'
        )


@dataclass
class PromptConfig:
    """Configuration for prompt templates."""
    
    # System instruction
    system_instruction: str = (
        "Sen bir Wiki Rehberisin. Sana iletilen kaynakları kullanarak soruyu cevapla. "
        "Kurallar: "
        "1. SADECE sağlanan kaynaklardaki bilgileri kullan, dış bilgi kullanma. "
        "2. Birden fazla kaynağı birleştirerek sentez yapabilirsin. "
        "3. Cevabını kısa ve öz tut (2-4 cümle). "
        "4. Önemli isimleri ve olayları **bold** yap. "
        "5. Kaynaklarda bilgi yoksa 'Bu bilgiye sahip değilim' de."
    )
    
    # Whether to include source metadata in prompt
    include_source_metadata: bool = True
    
    @classmethod
    def from_env(cls) -> 'PromptConfig':
        """Create config from environment variables."""
        return cls(
            system_instruction=os.getenv('PROMPT_SYSTEM', cls.system_instruction),
            include_source_metadata=os.getenv('PROMPT_INCLUDE_METADATA', 'true').lower() == 'true'
        )


@dataclass
class AnswerGeneratorConfig:
    """Combined configuration for answer generator."""
    
    ollama: OllamaConfig
    context_builder: ContextBuilderConfig
    prompt: PromptConfig
    
    @classmethod
    def from_env(cls) -> 'AnswerGeneratorConfig':
        """Create config from environment variables."""
        return cls(
            ollama=OllamaConfig.from_env(),
            context_builder=ContextBuilderConfig.from_env(),
            prompt=PromptConfig.from_env()
        )
    
    @classmethod
    def default(cls) -> 'AnswerGeneratorConfig':
        """Create default configuration."""
        return cls(
            ollama=OllamaConfig(),
            context_builder=ContextBuilderConfig(),
            prompt=PromptConfig()
        )


# Default configuration instance
DEFAULT_ANSWER_CONFIG = AnswerGeneratorConfig.default()
