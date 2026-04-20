"""
Query Rewriting and Expansion module for RAG system.

Uses an LLM to rewrite user queries into more descriptive expanded queries
that yield better retrieval results from vector and keyword search.
"""

import logging
from typing import Optional
from .ollama_client import OllamaClient, OllamaClientError
from .llm_config import OllamaConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryRewriterError(Exception):
    """Base exception for query rewriter errors."""
    pass

class QueryRewriter:
    """
    LLM-powered Query Rewriter and Expander.
    
    Takes a raw user query and asks the LLM to rewrite and expand it
    into a more comprehensive search query containing synonyms, entities,
    and related concepts for better retrieval.
    """
    
    def __init__(self, ollama_client: Optional[OllamaClient] = None):
        """
        Initialize the query rewriter.
        
        Args:
            ollama_client: Existing OllamaClient instance. If None, creates a new one.
        """
        if ollama_client is None:
            self.ollama_client = OllamaClient(OllamaConfig())
            logger.info("Initialized new OllamaClient for QueryRewriter")
        else:
            self.ollama_client = ollama_client
            
        self.system_prompt = (
            "You are an expert search query optimization assistant. "
            "Your task is to take a user's short or vague question and strictly rewrite it "
            "into a comprehensive BM25 keyword search string. "
            "RULES:\n"
            "1. Identify the core entities, concepts, and intent of the given query.\n"
            "2. Add relevant synonyms or specific related terms.\n"
            "3. DO NOT formulate an answer to the question.\n"
            "4. DO NOT provide any reasoning, bullet points, or breakdowns (e.g. absolutely no 'Breakdown:', 'Core entity', etc).\n"
            "5. OUTPUT ONLY THE FLAT KEYWORDS SEPARATED BY SPACES. No quotes, no intro text."
        )

    def rewrite_query(self, original_query: str) -> str:
        """
        Rewrite and expand the original query using the LLM.
        
        Args:
            original_query: The raw string query from the user.
            
        Returns:
            The expanded query string. If LLM fails, returns the original query as a fallback.
        """
        if not original_query or not original_query.strip():
            logger.warning("Empty query provided to QueryRewriter. Returning empty.")
            return ""
            
        try:
            prompt = f"Original Query: '{original_query}'\nExpanded Search Query:"
            logger.info(f"Rewriting query: '{original_query}'")
            
            expanded_query = self.ollama_client.generate(prompt, self.system_prompt)
            
            # Clean up the output in case LLM added quotes or newlines
            expanded_query = expanded_query.strip(' "\'\n')
            
            # Remove any hallucinated "Breakdown" sections if the LLM failed to follow rules
            if "Breakdown:" in expanded_query:
                expanded_query = expanded_query.split("Breakdown:")[0].strip()
            if "expanded_query" in expanded_query.lower():
                expanded_query = expanded_query.split(":")[-1].strip()
            
            if not expanded_query:
                logger.warning("Received empty expanded query. Falling back to original.")
                return original_query
                
            logger.info(f"Query expanded to: '{expanded_query[:100]}...'")
            return expanded_query
            
        except OllamaClientError as e:
            logger.error(f"LLM rewrite failed, falling back to original query. Error: {e}")
            return original_query
        except Exception as e:
            logger.error(f"Unexpected error during query rewriting: {e}")
            return original_query
