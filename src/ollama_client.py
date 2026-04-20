"""
Ollama HTTP client for local LLM inference.

Simple client for Ollama's OpenAI-compatible API.
"""

import logging
import requests
from typing import Optional, Dict, Any
from .llm_config import OllamaConfig, DEFAULT_ANSWER_CONFIG


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaClientError(Exception):
    """Base exception for Ollama client errors."""
    pass


class OllamaClient:
    """
    HTTP client for Ollama LLM API.
    
    Uses OpenAI-compatible /v1/chat/completions endpoint.
    """
    
    def __init__(self, config: Optional[OllamaConfig] = None):
        """
        Initialize Ollama client.
        
        Args:
            config: Configuration object. If None, uses default.
        """
        self.config = config or DEFAULT_ANSWER_CONFIG.ollama
        self.api_url = f"{self.config.base_url}/v1/chat/completions"
        
        logger.info(f"Ollama client initialized: {self.config.base_url}")
        logger.info(f"Model: {self.config.model}")
    
    def generate(
        self,
        prompt: str,
        system_message: Optional[str] = None
    ) -> str:
        """
        Generate answer from LLM.
        
        Args:
            prompt: User prompt/question with context.
            system_message: Optional system message.
        
        Returns:
            Generated answer text.
        
        Raises:
            OllamaClientError: If generation fails.
        """
        try:
            # Build messages
            messages = []
            
            if system_message:
                messages.append({
                    "role": "system",
                    "content": system_message
                })
            
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            # Build request payload
            payload = {
                "model": self.config.model,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "stream": False
            }
            
            logger.info(f"Sending request to Ollama: {self.api_url}")
            logger.debug(f"Payload: {payload}")
            
            # Make request
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=self.config.timeout
            )
            
            # Check response
            if response.status_code != 200:
                error_msg = f"Ollama API error: {response.status_code} - {response.text}"
                logger.error(error_msg)
                raise OllamaClientError(error_msg)
            
            # Parse response
            result = response.json()
            
            if 'choices' not in result or len(result['choices']) == 0:
                raise OllamaClientError("No choices in Ollama response")
            
            answer = result['choices'][0]['message']['content']
            
            logger.info("Successfully generated answer")
            logger.debug(f"Answer: {answer[:100]}...")
            
            return answer.strip()
            
        except requests.exceptions.Timeout:
            error_msg = f"Ollama request timeout after {self.config.timeout}s"
            logger.error(error_msg)
            raise OllamaClientError(error_msg)
        
        except requests.exceptions.ConnectionError as e:
            error_msg = f"Cannot connect to Ollama at {self.config.base_url}: {e}"
            logger.error(error_msg)
            raise OllamaClientError(error_msg)
        
        except Exception as e:
            error_msg = f"Ollama generation failed: {e}"
            logger.error(error_msg)
            raise OllamaClientError(error_msg) from e
    
    def health_check(self) -> bool:
        """
        Check if Ollama is running and accessible.
        
        Returns:
            True if Ollama is healthy, False otherwise.
        """
        try:
            # Try to hit the base URL
            response = requests.get(
                self.config.base_url,
                timeout=5
            )
            
            if response.status_code == 200:
                logger.info("Ollama health check: OK")
                return True
            else:
                logger.warning(f"Ollama health check failed: {response.status_code}")
                return False
                
        except Exception as e:
            logger.warning(f"Ollama health check failed: {e}")
            return False
