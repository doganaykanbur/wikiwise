"""
Semantic Chunker Module for RAG Systems

This module provides semantic chunking functionality for Wikipedia content,
splitting large sections into smaller, coherent chunks suitable for vector
database ingestion and RAG (Retrieval-Augmented Generation) systems.

Usage:
    from chunker import create_chunks
    
    chunks = create_chunks(scraped_data, source_url)
    for chunk in chunks:
        # Ingest into vector database
        vector_db.add(chunk['chunk_id'], chunk['content'], chunk)
"""

import hashlib
import re
from typing import List, Dict


def count_words(text: str) -> int:
    """
    Count words in a text string.
    
    Args:
        text: Input text
        
    Returns:
        Word count
    """
    return len(text.split())


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences while preserving sentence boundaries.
    
    Uses regex to split on sentence-ending punctuation followed by whitespace.
    Handles common abbreviations and edge cases.
    
    Args:
        text: Input text to split
        
    Returns:
        List of sentences
    """
    # Simple sentence splitting - handles most cases
    # Splits on . ! ? followed by space and capital letter or end of string
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip()]


def split_into_paragraphs(text: str) -> List[str]:
    """
    Split text into paragraphs.
    
    Args:
        text: Input text
        
    Returns:
        List of paragraphs
    """
    paragraphs = text.split('\n\n')
    return [p.strip() for p in paragraphs if p.strip()]


def extract_overlap(text: str, overlap_words: int) -> str:
    """
    Extract the last approximately N words from a text by preserving full sentences.
    
    Args:
        text: Input text
        overlap_words: Target word count for overlap
        
    Returns:
        Overlap text string
    """
    if not text:
        return ""
    
    sentences = split_into_sentences(text)
    overlap_sentences = []
    current_words = 0
    
    for sentence in reversed(sentences):
        words = count_words(sentence)
        if current_words + words > overlap_words and overlap_sentences:
            break
        overlap_sentences.insert(0, sentence)
        current_words += words
        
    return ' '.join(overlap_sentences)


def generate_chunk_id(page_title: str, section_header: str, chunk_index: int) -> str:
    """
    Generate a unique chunk ID.
    
    Creates a deterministic ID based on page title, section header, and chunk index.
    
    Args:
        page_title: Wikipedia page title
        section_header: Section header
        chunk_index: Index of the chunk within the section
        
    Returns:
        Unique chunk ID (hash-based)
    """
    # Create a unique string combining all components
    unique_str = f"{page_title}::{section_header}::{chunk_index}"
    
    # Generate a short hash
    hash_obj = hashlib.md5(unique_str.encode('utf-8'))
    return hash_obj.hexdigest()[:16]


def create_semantic_chunks(
    content: str,
    min_words: int = 300,
    max_words: int = 500,
    overlap_words: int = 75
) -> List[str]:
    """
    Split content into semantic chunks of approximately 300-500 words with 15% sliding overlap.
    
    This function:
    1. Splits content by paragraph boundaries first
    2. Combines paragraphs into chunks without exceeding max_words
    3. If a single paragraph exceeds max_words, splits by sentences
    4. Never cuts sentences in the middle
    5. Saves a trailing window of previous chunks for contextual overlap
    
    Args:
        content: Text content to chunk
        min_words: Minimum words per chunk (default: 300)
        max_words: Maximum words per chunk (default: 500)
        overlap_words: Target word length for window overlap (default: ~15% or 75 words)
        
    Returns:
        List of text chunks
    """
    if not content or not content.strip():
        return []
    
    paragraphs = split_into_paragraphs(content)
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for paragraph in paragraphs:
        paragraph_word_count = count_words(paragraph)
        
        # If adding this paragraph would exceed max_words
        if current_word_count + paragraph_word_count > max_words and current_chunk:
            # Save current chunk if it meets minimum
            chunk_text = '\n\n'.join(current_chunk)
            if count_words(chunk_text) >= min_words or not chunks:
                chunks.append(chunk_text)
            else:
                # If too small, try to add to previous chunk
                if chunks:
                    chunks[-1] = chunks[-1] + '\n\n' + chunk_text
                else:
                    chunks.append(chunk_text)
            
            # Start new chunk with overlap
            overlap_text = extract_overlap(chunks[-1], overlap_words)
            if overlap_text:
                current_chunk = [overlap_text]
                current_word_count = count_words(overlap_text)
            else:
                current_chunk = []
                current_word_count = 0
        
        # If a single paragraph is too large, split by sentences
        if paragraph_word_count > max_words:
            sentences = split_into_sentences(paragraph)
            sentence_chunk = []
            sentence_word_count = 0
            
            for sentence in sentences:
                sentence_words = count_words(sentence)
                
                if sentence_word_count + sentence_words > max_words and sentence_chunk:
                    # Save sentence chunk
                    chunk_text = ' '.join(sentence_chunk)
                    chunks.append(chunk_text)
                    
                    # Start new chunk with overlap
                    overlap_text = extract_overlap(chunk_text, overlap_words)
                    if overlap_text:
                        sentence_chunk = [overlap_text]
                        sentence_word_count = count_words(overlap_text)
                    else:
                        sentence_chunk = []
                        sentence_word_count = 0
                
                sentence_chunk.append(sentence)
                sentence_word_count += sentence_words
            
            # Add remaining sentences
            if sentence_chunk:
                remaining_text = ' '.join(sentence_chunk)
                if count_words(remaining_text) >= min_words or not chunks:
                    chunks.append(remaining_text)
                else:
                    if chunks:
                        chunks[-1] = chunks[-1] + ' ' + remaining_text
                    else:
                        chunks.append(remaining_text)
        else:
            # Add paragraph to current chunk
            current_chunk.append(paragraph)
            current_word_count += paragraph_word_count
    
    # Add any remaining content
    if current_chunk:
        chunk_text = '\n\n'.join(current_chunk)
        if count_words(chunk_text) >= min_words or not chunks:
            chunks.append(chunk_text)
        else:
            if chunks:
                chunks[-1] = chunks[-1] + '\n\n' + chunk_text
            else:
                chunks.append(chunk_text)
    
    return chunks


def create_chunks(
    scraped_data: Dict,
    source_url: str,
    min_words: int = 300,
    max_words: int = 500,
    overlap_words: int = 75
) -> List[Dict[str, str]]:
    """
    Create semantic chunks from scraped Wikipedia data.
    
    This is the main entry point for the chunker module. It takes the output
    from wiki_scraper.scrape_wiki() and converts it into chunks suitable for
    vector database ingestion.
    
    Args:
        scraped_data: Output from wiki_scraper.scrape_wiki()
                     Must contain 'title' and 'sections' keys
        source_url: Source Wikipedia URL
        min_words: Minimum words per chunk (default: 300)
        max_words: Maximum words per chunk (default: 500)
        overlap_words: Target word length for window overlap (default: ~15% or 75 words)
        
    Returns:
        List of chunk dictionaries, each containing:
            - chunk_id: Unique identifier
            - page_title: Wikipedia page title
            - section_header: Section header
            - content: Chunk text content
            - source_url: Source URL
            - word_count: Number of words in chunk
            
    Example:
        >>> from wiki_scraper import scrape_wiki
        >>> from chunker import create_chunks
        >>> 
        >>> url = "https://en.wikipedia.org/wiki/Python_(programming_language)"
        >>> data = scrape_wiki(url)
        >>> chunks = create_chunks(data, url)
        >>> print(f"Created {len(chunks)} chunks")
        >>> print(chunks[0]['chunk_id'])
    """
    page_title = scraped_data.get('title', 'Unknown')
    sections = scraped_data.get('sections', [])
    
    all_chunks = []
    
    for section in sections:
        section_header = section.get('header', 'Unknown Section')
        section_content = section.get('content', '')
        
        if not section_content:
            continue
        
        # Create semantic chunks for this section
        text_chunks = create_semantic_chunks(section_content, min_words, max_words, overlap_words)
        
        # Create chunk objects with metadata
        for idx, chunk_text in enumerate(text_chunks):
            # Formally embed title and section directly into chunk to boost sparse keyword/BM25 retrieval.
            # E.g. explicitly framing chunks helps query matching hit critical terms that might be outside the boundary limit.
            enriched_content = f"Page: {page_title}\nSection: {section_header}\n\n{chunk_text}"
            
            chunk_obj = {
                'chunk_id': generate_chunk_id(page_title, section_header, idx),
                'page_title': page_title,
                'section_header': section_header,
                'content': enriched_content,
                'source_url': source_url,
                'word_count': count_words(enriched_content)
            }
            all_chunks.append(chunk_obj)
    
    return all_chunks


def print_chunk_stats(chunks: List[Dict[str, str]]) -> None:
    """
    Print statistics about the generated chunks.
    
    Useful for debugging and validation.
    
    Args:
        chunks: List of chunk dictionaries
    """
    if not chunks:
        print("No chunks generated")
        return
    
    word_counts = [chunk['word_count'] for chunk in chunks]
    
    print(f"Total chunks: {len(chunks)}")
    print(f"Average words per chunk: {sum(word_counts) / len(word_counts):.1f}")
    print(f"Min words: {min(word_counts)}")
    print(f"Max words: {max(word_counts)}")
    print(f"\nChunks by section:")
    
    sections = {}
    for chunk in chunks:
        section = chunk['section_header']
        sections[section] = sections.get(section, 0) + 1
    
    for section, count in sections.items():
        print(f"  {section}: {count} chunks")


if __name__ == "__main__":
    # Example usage
    print("Chunker module loaded successfully")
    print("Use: from chunker import create_chunks")
