"""
Agentic RAG Module

LLM-driven dynamic scraping for WikiTool RAG system.
When current knowledge is insufficient, LLM suggests additional pages to scrape.
"""

import logging
import json
import re
from typing import List, Dict, Any, Optional
from .ollama_client import OllamaClient
from .llm_config import OllamaConfig
from .query_rewriter import QueryRewriter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgenticRAGError(Exception):
    """Base exception for agentic RAG errors."""
    pass


def analyze_answer_confidence(
    question: str,
    answer: str,
    ollama_client: Optional[OllamaClient] = None
) -> Dict[str, Any]:
    """
    Use LLM to analyze confidence in the generated answer.
    
    Args:
        question: Original user question
        answer: Generated answer
        ollama_client: Ollama client (creates new if None)
        
    Returns:
        Dictionary with:
            - confidence: Float 0-1
            - reasoning: Why this confidence level
    """
    if ollama_client is None:
        config = OllamaConfig()
        ollama_client = OllamaClient(config)
    
    prompt = f"""You just answered this question: "{question}"

Your answer was: "{answer}"

Rate your confidence in this answer on a scale of 0.0 to 1.0:
- 0.0-0.3: Very uncertain, missing critical information
- 0.4-0.6: Somewhat confident, but significant gaps exist
- 0.7-0.8: Confident, answer is well-supported by available information
- 0.9-1.0: Very confident, comprehensive and complete answer

Respond in JSON format:
{{
  "confidence": 0.X,
  "reasoning": "Brief explanation of why this confidence level"
}}

Respond with ONLY valid JSON, no other text."""

    try:
        logger.info("Analyzing answer confidence...")
        response = ollama_client.generate(prompt)
        
        # Extract JSON from response
        json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            confidence = float(result.get('confidence', 0.5))
            reasoning = result.get('reasoning', 'No reasoning provided')
            
            logger.info(f"Confidence: {confidence:.2f} - {reasoning}")
            
            return {
                'confidence': confidence,
                'reasoning': reasoning
            }
        else:
            logger.warning("Could not parse confidence JSON, defaulting to 0.5")
            return {
                'confidence': 0.5,
                'reasoning': 'Failed to parse LLM response'
            }
            
    except Exception as e:
        logger.error(f"Error analyzing confidence: {e}")
        return {
            'confidence': 0.5,
            'reasoning': f'Error: {str(e)}'
        }


def suggest_additional_pages(
    question: str,
    current_answer: str,
    current_pages: List[str],
    wiki_base_url: str,
    ollama_client: Optional[OllamaClient] = None,
    retrieved_chunks: Optional[List[Dict]] = None
) -> Dict[str, Any]:
    """
    Use LLM to suggest additional wiki pages to scrape.
    
    Args:
        question: Original user question
        current_answer: Current answer (potentially incomplete)
        current_pages: List of pages already scraped
        wiki_base_url: Base URL of wiki (e.g., "https://breakingbad.fandom.com")
        ollama_client: Ollama client (creates new if None)
        
    Returns:
        Dictionary with:
            - suggested_pages: List of page titles to scrape
            - reasoning: Why these pages would help
    """
    if ollama_client is None:
        config = OllamaConfig()
        ollama_client = OllamaClient(config)
    
    pages_list = "\n".join([f"- {page}" for page in current_pages[:10]])
    
    context_text = ""
    if retrieved_chunks:
        context_snippets = "\n\n".join([f"Snippet: {c.get('content', '')[:400]}..." for c in retrieved_chunks[:5]])
        context_text = f"\nCurrent retrieved context snippets that might contain references to missing pages:\n{context_snippets}\n"
    
    prompt = f"""Question: "{question}"

Current answer: "{current_answer}"

Current knowledge base includes these pages:
{pages_list}
{context_text}
The answer seems incomplete or uncertain. What 1-3 additional wiki pages would help provide a better, more complete answer?

IMPORTANT RULES:
1. Suggest **specific names, places, events, or episodes** related to the context of the question.
2. DO NOT suggest generic or overly broad terms like "History", "Ending", "Season 1".
3. ONLY suggest pages that are highly likely to exist exactly as titled on Wikipedia or Fandom.
4. If a general entity is already in the list, suggest sub-topics or specific related events.

Think about:
- What specific entity or event holds the answer? (e.g. "Cyprus Operation 1974", "Walter White", "Python programming language")
- What is the most likely exact title for that Wikipedia/Fandom page?
- Which key people, places, or technical terms are involved?

Respond in JSON format with page titles (not full URLs):
{{
  "suggested_pages": ["Sample Page Title 1", "Specific Event Name"],
  "reasoning": "The specific event holds the precise timeline details missing from the current answer."
}}

Respond with ONLY valid JSON, no other text"""

    try:
        logger.info("Requesting page suggestions from LLM...")
        response = ollama_client.generate(prompt)
        
        # Extract JSON from response
        # Find first { and last }
        start_idx = response.find('{')
        end_idx = response.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            json_str = response[start_idx:end_idx+1]
            try:
                result = json.loads(json_str)
            except json.JSONDecodeError:
                # Try to clean common issues (trailing commas, newlines)
                import ast
                try:
                    result = ast.literal_eval(json_str)
                except:
                    logger.warning("Failed to parse JSON with ast fallback")
                    return {
                        'suggested_pages': [],
                        'reasoning': 'Failed to parse LLM response'
                    }
            
            suggested_pages = result.get('suggested_pages', [])
            reasoning = result.get('reasoning', 'No reasoning provided')
            
            # Limit to 3 pages
            suggested_pages = suggested_pages[:3]
            
            logger.info(f"Suggested {len(suggested_pages)} pages: {suggested_pages}")
            logger.info(f"Reasoning: {reasoning}")
            
            return {
                'suggested_pages': suggested_pages,
                'reasoning': reasoning
            }
        else:
            logger.warning("Could not find JSON in response")
            return {
                'suggested_pages': [],
                'reasoning': 'Failed to parse LLM response'
            }
            
    except Exception as e:
        logger.error(f"Error getting page suggestions: {e}")
        return {
            'suggested_pages': [],
            'reasoning': f'Error: {str(e)}'
        }


def agentic_answer(
    question: str,
    hybrid_retriever,
    answer_generator,
    scraper_func,
    wiki_base_url: str,
    confidence_threshold: float = 0.7,
    max_iterations: int = 1
) -> Dict[str, Any]:
    """
    Main agentic RAG loop with dynamic scraping.
    
    Args:
        question: User's question
        hybrid_retriever: HybridRetriever instance
        answer_generator: AnswerGenerator instance
        scraper_func: Function to scrape pages (e.g., scrape_fandom)
        wiki_base_url: Base URL of wiki
        confidence_threshold: Trigger scraping below this (default: 0.7)
        max_iterations: Maximum agentic iterations (default: 1)
        
    Returns:
        Dictionary with:
            - answer: Final answer
            - sources: List of sources
            - confidence: Confidence score
            - reasoning: Confidence reasoning
            - additional_pages: List of pages scraped (if any)
            - iterations: Number of agentic iterations
    """
    logger.info(f"Starting agentic RAG for question: {question}")
    
    iterations = 0
    additional_pages_scraped = []
    
    # Rewrite the query to expand it for better retrieval
    try:
        rewriter = QueryRewriter(answer_generator.ollama_client)
        expanded_question = rewriter.rewrite_query(question)
    except Exception as e:
        logger.error(f"Failed to initialize QueryRewriter: {e}")
        expanded_question = question
        
    logger.info(f"Original Question: {question}")
    logger.info(f"Expanded Question: {expanded_question}")
    
    # Get current pages from vector store
    current_pages = set()
    try:
        # Try to get page titles from chunks using expanded question
        all_results = hybrid_retriever.query(expanded_question, top_k=20)
        for result in all_results:
            page_title = result.get('metadata', {}).get('page_title', 'Unknown')
            current_pages.add(page_title)
    except:
        current_pages = {'Unknown'}
    
    while iterations < max_iterations:
        iterations += 1
        logger.info(f"Agentic iteration {iterations}/{max_iterations}")
        
        # 1. Retrieve and generate answer
        # Use more chunks (20) to ensure we don't miss existing info, searching via expanded_question
        retrieved_chunks = hybrid_retriever.query(expanded_question, top_k=20)
        # Generate the answer using the original question
        response = answer_generator.generate_answer(question, retrieved_chunks)
        
        # 2. Analyze confidence
        confidence_analysis = analyze_answer_confidence(
            question,
            response['answer'],
            answer_generator.ollama_client
        )
        
        confidence = confidence_analysis['confidence']
        reasoning = confidence_analysis['reasoning']
        
        logger.info(f"Confidence: {confidence:.2f} (threshold: {confidence_threshold})")
        
        # 3. Check if we need more information (FIXED: was >= should be <)
        if confidence >= confidence_threshold:
            logger.info("Confidence sufficient, returning answer")
            response['confidence'] = confidence
            response['reasoning'] = reasoning
            response['additional_pages'] = additional_pages_scraped
            response['iterations'] = iterations
            response['retrieved_chunks'] = retrieved_chunks  # FIX: Add this
            return response
        
        # 4. Get page suggestions
        logger.info("Confidence below threshold, requesting page suggestions...")
        suggestions = suggest_additional_pages(
            question,
            response['answer'],
            list(current_pages),
            wiki_base_url,
            answer_generator.ollama_client,
            retrieved_chunks=retrieved_chunks
        )
        
        suggested_pages = suggestions['suggested_pages']
        
        if not suggested_pages:
            logger.info("No pages suggested, returning current answer")
            response['confidence'] = confidence
            response['reasoning'] = reasoning
            response['additional_pages'] = additional_pages_scraped
            response['iterations'] = iterations
            response['retrieved_chunks'] = retrieved_chunks
            response['expanded_question'] = expanded_question
            return response
        
        # 5. Scrape suggested pages
        logger.info(f"Validating and scraping {len(suggested_pages)} suggested pages...")
        new_chunks = []
        
        # Import search function
        from .fandom_scraper import search_fandom_pages
        from .wiki_scraper import search_wikipedia
        
        # Extract wiki name from base URL
        is_wikipedia = 'wikipedia.org' in wiki_base_url
        if is_wikipedia:
            try:
                # e.g., https://tr.wikipedia.org -> tr
                wiki_name = wiki_base_url.split('//')[1].split('.')[0]
            except:
                wiki_name = 'en'
        else:
            try:
                # e.g., https://breakingbad.fandom.com -> breakingbad
                wiki_name = wiki_base_url.split('//')[1].split('.')[0]
            except:
                wiki_name = 'breakingbad'  # Fallback
        
        for page_title in suggested_pages:
            try:
                # 1. Quick existence check for exact title
                page_to_scrape = None
                test_url = f"{wiki_base_url}/wiki/{page_title.replace(' ', '_')}"
                import requests
                try:
                    head_res = requests.head(test_url, headers={'User-Agent': 'WikiTool/1.0 (Local RAG System)'}, allow_redirects=True, timeout=5)
                    if head_res.status_code == 200:
                        page_to_scrape = page_title
                        logger.info(f"Exact page exists: {page_title}")
                except Exception:
                    pass
                
                # 2. If exact page doesn't exist, use search API
                if not page_to_scrape:
                    if is_wikipedia:
                        search_results = search_wikipedia(wiki_name, page_title, limit=3)
                    else:
                        search_results = search_fandom_pages(wiki_name, page_title, limit=3)
                    
                    if search_results:
                        import difflib
                        
                        # Exact match (case insensitive)
                        for res in search_results:
                            if res.lower() == page_title.lower():
                                page_to_scrape = res
                                break
                        
                        # Fuzzy match if no exact match
                        if not page_to_scrape:
                            matches = difflib.get_close_matches(page_title, search_results, n=1, cutoff=0.4)
                            if matches:
                                page_to_scrape = matches[0]
                                logger.info(f"Fuzzy matched: '{page_title}' -> '{page_to_scrape}'")
                            else:
                                if "season" in page_title.lower() or "episode" in page_title.lower():
                                    page_to_scrape = search_results[0]
                                    logger.info(f"Using top search result for episode: '{page_title}' -> '{page_to_scrape}'")
                                else:
                                    logger.warning(f"Search results {search_results} look irrelevant for '{page_title}'. Skipping.")
                                    continue
                    else:
                        logger.warning(f"Page '{page_title}' not found via search.")
                        continue
                
                if page_to_scrape:
                    # 2. Construct URL
                    page_url = f"{wiki_base_url}/wiki/{page_to_scrape.replace(' ', '_')}"
                    logger.info(f"Scraping: {page_url}")
                    
                    # 3. Scrape page
                    page_data = scraper_func(page_url)
                    
                    # 4. Get chunks
                    if 'chunks' in page_data and page_data['chunks']:
                        chunks = page_data['chunks']
                    else:
                        # Fallback to chunker
                        from .chunker import create_chunks
                        chunks = create_chunks(page_data, page_url)
                    
                    if chunks:
                        new_chunks.extend(chunks)
                        additional_pages_scraped.append(page_to_scrape)
                        current_pages.add(page_to_scrape)
                        logger.info(f"Added {len(chunks)} chunks from {page_to_scrape}")
                    else:
                        logger.warning(f"No content extracted from {page_to_scrape}")
                
            except Exception as e:
                logger.warning(f"Failed to scrape {page_title}: {e}")
                continue
        
        # 6. Add new chunks to retrievers
        if new_chunks:
            logger.info(f"Adding {len(new_chunks)} new chunks to knowledge base")
            hybrid_retriever.vector_store.add_chunks(new_chunks)
            hybrid_retriever.keyword_retriever.add_chunks(new_chunks)
        else:
            logger.info("No new chunks added, returning current answer")
            response['confidence'] = confidence
            response['reasoning'] = reasoning
            response['additional_pages'] = additional_pages_scraped
            response['iterations'] = iterations
            return response
    
    # Max iterations reached
    logger.info(f"Max iterations ({max_iterations}) reached")
    
    # Final answer with all accumulated knowledge
    # Retrieve more chunks (20) using expanded question to ensure new content is included
    retrieved_chunks = hybrid_retriever.query(expanded_question, top_k=20)
    final_response = answer_generator.generate_answer(question, retrieved_chunks)
    
    # Final confidence check
    final_confidence = analyze_answer_confidence(
        question,
        final_response['answer'],
        answer_generator.ollama_client
    )
    
    final_response['confidence'] = final_confidence['confidence']
    final_response['reasoning'] = final_confidence['reasoning']
    final_response['additional_pages'] = additional_pages_scraped
    final_response['iterations'] = iterations
    final_response['retrieved_chunks'] = retrieved_chunks
    final_response['expanded_question'] = expanded_question
    
    return final_response


if __name__ == "__main__":
    # Example usage
    print("Agentic RAG module loaded successfully")
    print("Use: from src.agentic_rag import agentic_answer")
