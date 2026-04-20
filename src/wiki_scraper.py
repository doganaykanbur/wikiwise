"""
Wiki Scraper Module

A production-ready module for extracting clean semantic content from wiki pages.
Supports Wikipedia, Fandom wikis, and other MediaWiki-based sites.

Usage:
    from wiki_scraper import scrape_wiki
    
    # Wikipedia
    result = scrape_wiki("https://en.wikipedia.org/wiki/Python_(programming_language)")
    
    # Fandom
    result = scrape_wiki("https://minecraft.fandom.com/wiki/Diamond")
    
    print(result['title'])
    for section in result['sections']:
        print(section['header'], section['content'])
"""

import requests
from bs4 import BeautifulSoup
from typing import Dict, List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WikiScraperError(Exception):
    """Base exception for wiki scraper errors."""
    pass


class FetchError(WikiScraperError):
    """Raised when fetching the page fails."""
    pass


class ParseError(WikiScraperError):
    """Raised when parsing the page fails."""
    pass


def fetch_html(url: str, timeout: int = 30) -> str:
    """
    Fetch HTML content from a given URL.
    
    Args:
        url: The wiki page URL to fetch (Wikipedia, Fandom, etc.)
        timeout: Request timeout in seconds (default: 30)
        
    Returns:
        Raw HTML content as string
        
    Raises:
        FetchError: If the request fails or returns non-200 status
    """
    try:
        logger.info(f"Fetching URL: {url}")
        
        # More comprehensive headers for better compatibility
        headers = {
            'User-Agent': 'WikiTool/1.0 (Local RAG System)',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'DNT': '1',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0',
        }
        
        response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        response.raise_for_status()
        logger.info(f"Successfully fetched {len(response.text)} bytes")
        return response.text
    except requests.exceptions.Timeout:
        raise FetchError(f"Request timed out after {timeout} seconds")
    except requests.exceptions.HTTPError as e:
        # Special handling for 403 Forbidden (common with Fandom)
        if e.response.status_code == 403 and 'fandom.com' in url.lower():
            raise FetchError(
                f"403 Forbidden: Fandom wikis use bot protection. "
                f"Please use Wikipedia URLs instead, or see FANDOM_SUPPORT.md for alternatives."
            )
        raise FetchError(f"HTTP error: {str(e)}")
    except requests.exceptions.RequestException as e:
        raise FetchError(f"Failed to fetch URL: {str(e)}")


def clean_html(soup: BeautifulSoup) -> BeautifulSoup:
    """
    Remove unwanted elements from the parsed HTML.
    
    Removes navigation bars, sidebars, infoboxes, references, footer elements,
    and other non-content sections.
    
    Args:
        soup: BeautifulSoup object containing the parsed HTML
        
    Returns:
        Cleaned BeautifulSoup object
    """
    logger.info("Cleaning HTML content")
    
    # Remove navigation elements
    for nav in soup.find_all(['nav', 'header']):
        nav.decompose()
    
    # Remove sidebars and infoboxes
    for sidebar in soup.find_all(['aside', 'table'], class_=lambda x: x and (
        'infobox' in x.lower() or 
        'sidebar' in x.lower() or 
        'navbox' in x.lower() or
        'metadata' in x.lower()
    )):
        sidebar.decompose()
    
    # Remove specific Wikipedia elements by class/id
    unwanted_selectors = [
        {'class': 'mw-editsection'},  # Edit links
        {'class': 'reference'},  # Reference markers
        {'class': 'reflist'},  # Reference lists
        {'class': 'navbox'},  # Navigation boxes
        {'class': 'vertical-navbox'},
        {'class': 'sistersitebox'},
        {'class': 'noprint'},
        {'id': 'toc'},  # Table of contents
        {'role': 'navigation'},
        {'class': 'thumbcaption'},  # Image captions (optional)
    ]
    
    for selector in unwanted_selectors:
        for element in soup.find_all(**selector):
            element.decompose()
    
    # Note: We do not aggressively delete trailing siblings here anymore.
    # The `parse_content` function explicitly handles skipping over
    # non-content sections like "References", "See also", "Notes"
    # without destroying the rest of the flat HTML structure.

    
    # Remove footer elements
    for footer in soup.find_all('footer'):
        footer.decompose()
    
    # Remove script and style tags
    for element in soup.find_all(['script', 'style']):
        element.decompose()
    
    logger.info("HTML cleaning complete")
    return soup


def parse_content(soup: BeautifulSoup) -> Dict[str, any]:
    """
    Parse cleaned HTML into structured content.
    
    Extracts the page title, section headers (h2, h3), and paragraph text
    into a structured dictionary format.
    
    Args:
        soup: Cleaned BeautifulSoup object
        
    Returns:
        Dictionary containing:
            - title: Page title
            - sections: List of dicts with 'header' and 'content' keys
            
    Raises:
        ParseError: If critical elements cannot be found
    """
    logger.info("Parsing content structure")
    
    # Extract title - try multiple selectors for robustness
    title_element = (
        soup.find('span', class_='mw-page-title-main') or
        soup.find('h1', class_='firstHeading') or 
        soup.find('h1', id='firstHeading') or
        soup.find('h1')
    )
    if not title_element:
        raise ParseError("Could not find page title")
    
    title = title_element.get_text().strip()
    logger.info(f"Found title: {title}")
    
    # Find main content area
    content_div = soup.find('div', {'id': 'mw-content-text'}) or soup.find('div', {'class': 'mw-parser-output'})
    if not content_div:
        raise ParseError("Could not find main content area")
    
    # Get the actual parser output div
    parser_output = content_div.find('div', class_='mw-parser-output')
    if parser_output:
        content_div = parser_output
    
    sections = []
    current_section = {"header": "Introduction", "content": ""}
    
    # Get all paragraphs, headers, and list/quote blocks
    all_elements = content_div.find_all(['h2', 'h3', 'p', 'ul', 'ol', 'blockquote'])
    
    for element in all_elements:
        if element.name in ['h2', 'h3']:
            # Save previous section if it has content
            if current_section is not None and current_section['content'].strip():
                sections.append(current_section)
            
            # Start new section
            header_text = element.get_text().strip()
            # Remove edit links and brackets
            header_text = header_text.replace('[edit]', '').strip()
            
            # Skip if this is a references/external links section
            if any(keyword in header_text.lower() for keyword in ['references', 'external links', 'see also', 'notes', 'bibliography', 'further reading']):
                current_section = None
                continue
                
            current_section = {"header": header_text, "content": ""}
            
        elif element.name in ['p', 'ul', 'ol', 'blockquote'] and current_section is not None:
            # Add element text to current section
            paragraph_text = element.get_text().strip()
            # Skip empty elements and coordinate data
            if paragraph_text and not paragraph_text.startswith('Coordinates:'):
                if current_section['content']:
                    current_section['content'] += "\n\n"
                current_section['content'] += paragraph_text
    
    # Add the last section
    if current_section and current_section['content'].strip():
        sections.append(current_section)
    
    logger.info(f"Parsed {len(sections)} sections")
    
    return {
        "title": title,
        "sections": sections
    }


def search_wikipedia(language_code: str, query: str, limit: int = 5) -> List[str]:
    """
    Search Wikipedia for pages matching the query.
    
    Args:
        language_code: e.g., 'en', 'tr'
        query: Search term
        limit: Max results to return
        
    Returns:
        List of matching page titles.
    """
    url = f"https://{language_code}.wikipedia.org/w/api.php"
    params = {
        "action": "opensearch",
        "search": query,
        "limit": limit,
        "namespace": 0,
        "format": "json"
    }
    
    headers = {
        'User-Agent': 'WikiTool/1.0 (Local RAG System)'
    }
    
    try:
        logger.info(f"Searching Wikipedia ({language_code}) for: {query}")
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # opensearch returns [query, [titles], [descriptions], [urls]]
        if len(data) > 1 and data[1]:
            results = data[1]
            logger.info(f"Found {len(results)} results")
            return results
            
        logger.warning(f"No results found for '{query}'")
        return []
        
    except Exception as e:
        logger.error(f"Search failed for {query}: {e}")
        return []


def scrape_wiki(url: str, timeout: int = 10) -> Dict[str, any]:
    """
    Main function to scrape a Wikipedia page and return structured content.
    
    This is the primary entry point for the module. It orchestrates fetching,
    cleaning, and parsing of Wikipedia pages.
    
    Args:
        url: Wikipedia page URL to scrape
        timeout: Request timeout in seconds (default: 10)
        
    Returns:
        Dictionary containing:
            - title: Page title
            - sections: List of dicts with 'header' and 'content' keys
            - source_url: The source URL (added for RAG integration)
            
    Raises:
        FetchError: If fetching the page fails
        ParseError: If parsing the page fails
        WikiScraperError: For other scraping errors
        
    Example:
        >>> result = scrape_wiki("https://en.wikipedia.org/wiki/Python_(programming_language)")
        >>> print(result['title'])
        Python (programming language)
        >>> print(len(result['sections']))
        15
    """
    try:
        # Step 1: Fetch HTML
        html_content = fetch_html(url, timeout)
        
        # Step 2: Parse with BeautifulSoup
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Step 3: Clean HTML
        cleaned_soup = clean_html(soup)
        
        # Step 4: Parse content
        structured_content = parse_content(cleaned_soup)
        
        # Add source URL for RAG integration
        structured_content['source_url'] = url
        
        logger.info("Scraping completed successfully")
        return structured_content
        
    except (FetchError, ParseError):
        # Re-raise specific errors
        raise
    except Exception as e:
        # Catch any unexpected errors
        logger.error(f"Unexpected error during scraping: {str(e)}")
        raise WikiScraperError(f"Scraping failed: {str(e)}")


if __name__ == "__main__":
    # Example usage
    test_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    try:
        result = scrape_wiki(test_url)
        print(f"Title: {result['title']}\n")
        print(f"Found {len(result['sections'])} sections:\n")
        for i, section in enumerate(result['sections'][:3], 1):  # Show first 3 sections
            print(f"{i}. {section['header']}")
            print(f"   Content preview: {section['content'][:100]}...\n")
    except WikiScraperError as e:
        print(f"Error: {e}")
