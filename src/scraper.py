"""
Unified Wiki Scraper

Automatically detects and routes to the appropriate scraper:
- Wikipedia -> wiki_scraper.py
- Fandom -> fandom_scraper.py

Usage:
    from scraper import scrape_any_wiki
    
    # Works with both Wikipedia and Fandom
    result = scrape_any_wiki("https://en.wikipedia.org/wiki/Python")
    result = scrape_any_wiki("https://breakingbad.fandom.com/wiki/Walter_White")
"""

from typing import Dict
import logging

from .wiki_scraper import scrape_wiki, WikiScraperError
from .fandom_scraper import scrape_fandom, FandomScraperError

logger = logging.getLogger(__name__)


def is_fandom_url(url: str) -> bool:
    """Check if URL is a Fandom wiki."""
    return 'fandom.com' in url.lower()


def is_wikipedia_url(url: str) -> bool:
    """Check if URL is Wikipedia."""
    return 'wikipedia.org' in url.lower()


def scrape_any_wiki(url: str) -> Dict:
    """
    Scrape any wiki URL (Wikipedia or Fandom).
    
    Automatically detects the wiki type and uses the appropriate scraper.
    
    Args:
        url: Wiki page URL (Wikipedia or Fandom)
        
    Returns:
        Dictionary containing:
            - title: Page title
            - sections: List of sections with headers and content (Wikipedia format)
            - chunks: List of semantic chunks (Fandom format, optional)
            - source_url: Original URL
            
    Raises:
        WikiScraperError: If scraping fails
        FandomScraperError: If Fandom scraping fails
        ValueError: If URL type is not supported
        
    Example:
        >>> # Wikipedia
        >>> result = scrape_any_wiki("https://en.wikipedia.org/wiki/Python")
        
        >>> # Fandom
        >>> result = scrape_any_wiki("https://minecraft.fandom.com/wiki/Diamond")
    """
    logger.info(f"Auto-detecting wiki type for: {url}")
    
    if is_fandom_url(url):
        logger.info("Detected: Fandom wiki")
        # Fandom scraper returns chunks directly
        chunks = scrape_fandom(url)
        
        if not chunks:
            raise FandomScraperError("No content extracted from Fandom page")
        
        # Convert chunks to sections format for compatibility
        sections = []
        current_section = None
        current_content = []
        
        for chunk in chunks:
            if current_section != chunk['section_header']:
                # Save previous section
                if current_section and current_content:
                    sections.append({
                        'header': current_section,
                        'content': ' '.join(current_content)
                    })
                
                # Start new section
                current_section = chunk['section_header']
                current_content = [chunk['content']]
            else:
                current_content.append(chunk['content'])
        
        # Add last section
        if current_section and current_content:
            sections.append({
                'header': current_section,
                'content': ' '.join(current_content)
            })
        
        return {
            'title': chunks[0]['page_title'],
            'sections': sections,
            'chunks': chunks,  # Include raw chunks for direct use
            'source_url': url
        }
    
    elif is_wikipedia_url(url):
        logger.info("Detected: Wikipedia")
        return scrape_wiki(url)
    
    else:
        # Try Wikipedia scraper as fallback (works for most MediaWiki sites)
        logger.info("Unknown wiki type, trying Wikipedia scraper")
        try:
            return scrape_wiki(url)
        except WikiScraperError as e:
            raise ValueError(
                f"Unsupported wiki URL: {url}. "
                f"Only Wikipedia and Fandom wikis are supported. "
                f"Original error: {e}"
            )


if __name__ == "__main__":
    # Test both types
    test_urls = [
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "https://breakingbad.fandom.com/wiki/Walter_White",
    ]
    
    for url in test_urls:
        print(f"\n{'='*80}")
        print(f"Testing: {url}")
        print('='*80)
        
        try:
            result = scrape_any_wiki(url)
            print(f"✓ Title: {result['title']}")
            print(f"✓ Sections: {len(result['sections'])}")
            print(f"✓ First section: {result['sections'][0]['header']}")
        except Exception as e:
            print(f"✗ Error: {e}")
