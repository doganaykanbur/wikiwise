"""
Prompt templates for RAG answer generation.

Builds strict, deterministic prompts that prevent hallucination
and enforce context-only answers.
"""

from .llm_config import PromptConfig, DEFAULT_ANSWER_CONFIG


class PromptTemplate:
    """
    Builds prompts for LLM answer generation.
    
    Enforces strict rules:
    - Answer ONLY from provided context
    - No external knowledge
    - No hallucination
    - Concise but complete answers
    """
    
    def __init__(self, config: PromptConfig = None):
        """
        Initialize prompt template.
        
        Args:
            config: Configuration object. If None, uses default.
        """
        self.config = config or DEFAULT_ANSWER_CONFIG.prompt
    
    def build_prompt(self, question: str, context: str) -> str:
        """
        Build complete prompt for LLM.
        
        Args:
            question: User's question.
            context: Retrieved context string.
        
        Returns:
            Formatted prompt string.
        
        Raises:
            ValueError: If question or context is empty.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")
        
        if not context or not context.strip():
            # Return prompt that will trigger "insufficient context" response
            return self._build_insufficient_context_prompt(question)
        
        prompt = f"""{self.config.system_instruction}

CONTEXT:
{context}

QUESTION:
{question}

INSTRUCTIONS:
1. Answer using ONLY information from the context above
2. You MAY synthesize information from multiple context chunks
3. Do NOT use your general knowledge or training data
4. If the context does not contain relevant information, respond with: "not enough information"
5. Keep your answer SHORT: 2-4 sentences maximum. Summarize, do not narrate every detail.
6. DO NOT generate follow-up questions or conversational filler. Stop immediately after answering.

ANSWER:"""
        
        return prompt
    
    def _build_insufficient_context_prompt(self, question: str) -> str:
        """
        Build prompt for when context is insufficient.
        
        Args:
            question: User's question.
        
        Returns:
            Prompt that will trigger insufficient context response.
        """
        prompt = f"""{self.config.system_instruction}

CONTEXT:
[No relevant context found]

QUESTION:
{question}

INSTRUCTIONS:
The context is empty or insufficient. Respond with: "The provided sources do not contain enough information to answer this question."

ANSWER:"""
        
        return prompt
    
    def get_system_message(self) -> str:
        """
        Get system message for chat-based APIs.
        
        Returns:
            System instruction string.
        """
        return self.config.system_instruction
    
    def build_user_message(self, question: str, context: str) -> str:
        """
        Build user message for chat-based APIs.
        
        Args:
            question: User's question.
            context: Retrieved context string.
        
        Returns:
            User message string.
        """
        if not context or not context.strip():
            return f"""CONTEXT:
[No relevant context found]

QUESTION:
{question}

Please respond with: "The provided sources do not contain enough information to answer this question."
"""
        
        return f"""CONTEXT:
{context}

QUESTION:
{question}

Answer in 2-4 sentences using ONLY the context above. Do NOT narrate the full plot. Stop immediately after answering."""
