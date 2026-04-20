"""
Answer generator for RAG system.

Orchestrates context building, prompt generation, and LLM inference
to produce final answers with source citations.
"""

import logging
from typing import List, Dict, Any, Optional
from .context_builder import ContextBuilder
from .prompt_template import PromptTemplate
from .ollama_client import OllamaClient, OllamaClientError
from .llm_config import AnswerGeneratorConfig, DEFAULT_ANSWER_CONFIG


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnswerGeneratorError(Exception):
    """Base exception for answer generator errors."""
    pass


class AnswerGenerator:
    """
    Production-quality answer generator for RAG systems.
    
    Orchestrates:
    - Context building from retrieved chunks
    - Prompt template generation
    - LLM inference via Ollama
    - Source extraction and formatting
    
    Returns structured responses with answers and citations.
    """
    
    def __init__(self, config: Optional[AnswerGeneratorConfig] = None):
        """
        Initialize answer generator.
        
        Args:
            config: Configuration object. If None, uses DEFAULT_ANSWER_CONFIG.
        
        Raises:
            AnswerGeneratorError: If initialization fails.
        """
        self.config = config or DEFAULT_ANSWER_CONFIG
        
        try:
            # Initialize components
            self.context_builder = ContextBuilder(self.config.context_builder)
            self.prompt_template = PromptTemplate(self.config.prompt)
            self.ollama_client = OllamaClient(self.config.ollama)
            
            logger.info("Answer generator initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize answer generator: {e}")
            raise AnswerGeneratorError(f"Initialization failed: {e}") from e
    
    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate answer from question and retrieved chunks.
        
        Args:
            question: User's question.
            retrieved_chunks: List of chunks from vector store with format:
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
            Structured response:
                {
                    "question": str,
                    "answer": str,
                    "sources": [
                        {
                            "page_title": str,
                            "section_header": str,
                            "source_url": str
                        }
                    ]
                }
        
        Raises:
            AnswerGeneratorError: If generation fails.
            ValueError: If inputs are invalid.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")
        
        try:
            logger.info(f"Generating answer for: '{question[:50]}...'")
            
            # Check if context is sufficient
            if not self.context_builder.has_sufficient_context(retrieved_chunks):
                logger.warning("Insufficient context for question")
                return {
                    "question": question,
                    "answer": "The provided sources do not contain enough information to answer this question.",
                    "sources": []
                }
            
            # Build context and extract sources
            context, sources = self.context_builder.build_context(retrieved_chunks)
            
            logger.info(f"Built context from {len(sources)} sources")
            
            # Build prompt
            prompt = self.prompt_template.build_prompt(question, context)
            system_message = self.prompt_template.get_system_message()
            
            # Generate answer
            try:
                answer = self.ollama_client.generate(prompt, system_message)
            except OllamaClientError as e:
                logger.error(f"LLM generation failed: {e}")
                raise AnswerGeneratorError(f"LLM generation failed: {e}") from e
            
            # Build response
            response = {
                "question": question,
                "answer": answer,
                "sources": sources
            }
            
            logger.info("Answer generated successfully")
            
            return response
            
        except ValueError as e:
            logger.error(f"Invalid input: {e}")
            raise
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            raise AnswerGeneratorError(f"Answer generation failed: {e}") from e
    
    def health_check(self) -> Dict[str, bool]:
        """
        Check health of all components.
        
        Returns:
            Dictionary with component health status.
        """
        return {
            "ollama": self.ollama_client.health_check(),
            "context_builder": True,  # Always healthy if initialized
            "prompt_template": True   # Always healthy if initialized
        }
