"""
Enhanced Fandom scraper with portal page detection.

Detects portal/main pages with minimal content and automatically
extracts links to main articles for better RAG content.
"""

import requests
from bs4 import BeautifulSoup
from typing import Dict, List
import logging
import re
from urllib.parse import urlparse, urljoin
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FandomScraperError(Exception):
    """Base exception for Fandom scraper errors."""
    pass


def extract_wiki_info(url: str) -> tuple:
    """Extract wiki name and page title from Fandom URL."""
    parsed = urlparse(url)
    hostname = parsed.hostname or ''
    wiki_name = hostname.split('.')[0]
    
    path_parts = parsed.path.split('/wiki/')
    if len(path_parts) < 2:
        raise FandomScraperError(f"Invalid Fandom URL format: {url}")
    
    page_title = path_parts[1].strip('/')
    return wiki_name, page_title


def is_portal_page(chunks: List[Dict], page_title: str) -> bool:
    """
    Detect if this is a portal/main page with minimal content.
    
    Portal pages typically have:
    - Very few chunks (< 5)
    - Page title contains "Wiki", "Portal", "Main_Page"
    - Mostly navigation/disambiguation content
    """
    # Check title
    if any(keyword in page_title for keyword in ['Wiki', 'Portal', 'Main_Page', 'Main']):
        return True
    
    # Check chunk count
    if len(chunks) < 5:
        # Check if content is mostly disambiguation
        if chunks:
            first_content = chunks[0]['content'].lower()
            if 'disambiguation' in first_content or 'refer to' in first_content:
                return True
    
    return False


def extract_main_articles(wiki_name: str, page_title: str) -> List[str]:
    """
    Extract main article links from a portal page.
    
    Returns list of page titles to scrape.
    """
    logger.info(f"Extracting main articles from portal: {page_title}")
    
    api_url = f"https://{wiki_name}.fandom.com/api.php"
    
    params = {
        'action': 'parse',
        'page': page_title,
        'format': 'json',
        'prop': 'links',
    }
    
    try:
        response = requests.get(api_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if 'parse' not in data or 'links' not in data['parse']:
            return []
        
        # Get all internal links
        links = data['parse']['links']
        
        # Filter to main namespace articles (ns=0)
        # Exclude special pages, categories, templates
        main_articles = []
        for link in links:
            if link.get('ns') == 0:  # Main namespace
                title = link.get('*', '')
                # Exclude meta pages
                if not any(keyword in title for keyword in ['Category:', 'Template:', 'File:', 'Help:']):
                    main_articles.append(title)
        
        # Return top articles most likely to be main content
        # Prioritize: characters > episodes > items > locations > seasons
        priority_keywords = {
            'character': 25,  # Increased priority
            'episode': 15,
            'item': 10,
            'location': 8,
            'season': 5,
        }
        
        def priority_score(title):
            score = 0
            title_lower = title.lower()
            
            # Check for priority keywords
            for keyword, weight in priority_keywords.items():
                if keyword in title_lower:
                    score += weight
            
            # Boost specific character/episode patterns
            # Expanded list of major characters
            major_characters = [
                'walter', 'jesse', 'saul', 'gus', 'hank', 'skyler', 
                'mike', 'marie', 'tuco', 'hector', 'lydia', 'todd', 
                'badger', 'skinny', 'jane', 'gale'
            ]
            if any(name in title_lower for name in major_characters):
                score += 40  # Increased bonus
            
            # Penalize Better Call Saul content heavily
            if 'better call saul' in title_lower:
                score -= 100  # Strong penalty to push to bottom
            
            # Penalize season pages (too broad)
            if 'season' in title_lower and 'episode' not in title_lower:
                score -= 10
            
            # Prefer shorter titles (likely main articles)
            score -= len(title) * 0.1
            
            return score
        
        # Filter out Better Call Saul completely if requested
        # For now, just sort them to the bottom
        main_articles.sort(key=priority_score, reverse=True)
        
        # Remove Better Call Saul articles from the top list if we have enough other content
        filtered_articles = [a for a in main_articles if 'Better Call Saul' not in a]
        
        # If we have enough pure Breaking Bad content, use that. Otherwise fallback to mixed.
        if len(filtered_articles) >= 15:
            main_articles = filtered_articles
        
        logger.info(f"Found {len(main_articles)} main articles after filtering")
        
        # Return top 20
        return main_articles[:20]
        
    except Exception as e:
        logger.warning(f"Failed to extract main articles: {e}")
        return []


def clean_text(text: str) -> str:
    """Clean extracted text."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\[edit\]', '', text)
    text = re.sub(r'\[\d+\]', '', text)
    return text.strip()


def chunk_text(text: str, min_words: int = 150, max_words: int = 250) -> List[str]:
    """Split text into semantic chunks of 150-250 words."""
    words = text.split()
    chunks = []
    current_chunk = []
    
    for word in words:
        current_chunk.append(word)
        
        if len(current_chunk) >= max_words:
            chunks.append(' '.join(current_chunk))
            current_chunk = []
        elif len(current_chunk) >= min_words and word.endswith(('.', '!', '?')):
            chunks.append(' '.join(current_chunk))
            current_chunk = []
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


def scrape_fandom_page(wiki_name: str, page_title: str, source_url: str) -> List[Dict]:
    """
    Scrape a single Fandom page and return chunks.
    """
    api_url = f"https://{wiki_name}.fandom.com/api.php"
    
    params = {
        'action': 'parse',
        'page': page_title,
        'format': 'json',
        'prop': 'text|displaytitle',
        'disabletoc': 1,
    }
    
    try:
        response = requests.get(api_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if 'error' in data:
            logger.warning(f"API error for {page_title}: {data['error'].get('info')}")
            return []
        
        if 'parse' not in data:
            return []
        
        parse_data = data['parse']
        title = clean_text(parse_data.get('displaytitle', page_title.replace('_', ' ')))
        html_content = parse_data['text']['*']
        
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove unwanted elements
        for unwanted in soup.find_all(['script', 'style', 'noscript']):
            unwanted.decompose()
        
        for table in soup.find_all('table', class_=lambda x: x and any(
            cls in str(x).lower() for cls in ['infobox', 'navbox', 'wikitable']
        )):
            table.decompose()
        
        for ref in soup.find_all(['sup', 'span'], class_=lambda x: x and 'reference' in str(x).lower()):
            ref.decompose()
        
        main_content = soup.find('div', class_='mw-parser-output')
        if not main_content:
            main_content = soup
        
        chunks = []
        current_section = "Introduction"
        current_content = []
        chunk_index = 0
        
        for element in main_content.find_all(['h2', 'h3', 'h4', 'p']):
            if element.find_parent(['table', 'aside']):
                continue
            
            if element.name in ['h2', 'h3', 'h4']:
                if current_content:
                    section_text = ' '.join(current_content)
                    section_text = clean_text(section_text)
                    
                    if section_text and len(section_text.split()) > 20:
                        section_chunks = chunk_text(section_text)
                        
                        for chunk_text_content in section_chunks:
                            chunks.append({
                                'chunk_id': str(uuid.uuid4()),  # Unique ID
                                'page_title': title,
                                'section_header': current_section,
                                'content': chunk_text_content,
                                'source_url': source_url,
                                'word_count': len(chunk_text_content.split())
                            })
                            chunk_index += 1
                
                header_text = element.get_text().strip()
                header_text = clean_text(header_text)
                
                if any(keyword in header_text.lower() for keyword in 
                       ['references', 'external links', 'see also', 'notes', 'navigation']):
                    current_section = None
                    current_content = []
                    continue
                
                current_section = header_text
                current_content = []
                
            elif element.name == 'p' and current_section:
                para_text = element.get_text().strip()
                if para_text and len(para_text.split()) > 5:
                    current_content.append(para_text)
        
        if current_content and current_section:
            section_text = ' '.join(current_content)
            section_text = clean_text(section_text)
            
            if section_text and len(section_text.split()) > 20:
                section_chunks = chunk_text(section_text)
                
                for chunk_text_content in section_chunks:
                    chunks.append({
                        'chunk_id': str(uuid.uuid4()),  # Unique ID
                        'page_title': title,
                        'section_header': current_section,
                        'content': chunk_text_content,
                        'source_url': source_url,
                        'word_count': len(chunk_text_content.split())
                    })
                    chunk_index += 1
        
        return chunks
        
    except Exception as e:
        logger.warning(f"Failed to scrape {page_title}: {e}")
        return []


def scrape_fandom(url: str) -> List[Dict]:
    """
    Scrape Fandom wiki page with smart portal detection.
    
    If the page is a portal/main page with minimal content,
    automatically extracts and scrapes main articles.
    """
    logger.info(f"Scraping Fandom URL: {url}")
    
    wiki_name, page_title = extract_wiki_info(url)
    
    # Try scraping the page
    chunks = scrape_fandom_page(wiki_name, page_title, url)
    
    # Check if it's a portal page
    if is_portal_page(chunks, page_title):
        logger.info(f"Detected portal page: {page_title}")
        logger.info("Extracting main articles for richer content...")
        
        # Get main articles
        main_articles = extract_main_articles(wiki_name, page_title)
        
        if main_articles:
            logger.info(f"Scraping {len(main_articles)} main articles...")
            
            all_chunks = []
            for article_title in main_articles[:20]:  # Scrape top 20 (increased from 10)
                article_url = f"https://{wiki_name}.fandom.com/wiki/{article_title.replace(' ', '_')}"
                article_chunks = scrape_fandom_page(wiki_name, article_title.replace(' ', '_'), article_url)
                all_chunks.extend(article_chunks)
                logger.info(f"  - {article_title}: {len(article_chunks)} chunks")
            
            if all_chunks:
                logger.info(f"Successfully created {len(all_chunks)} chunks from {len(main_articles[:20])} articles")
                return all_chunks
    
    logger.info(f"Successfully created {len(chunks)} chunks from {page_title}")
    return chunks


if __name__ == "__main__":
    # Test with portal page
    test_url = "https://breakingbad.fandom.com/wiki/Breaking_Bad_Wiki"
    
    try:
        chunks = scrape_fandom(test_url)
        print(f"Total chunks: {len(chunks)}\n")
        
        if chunks:
            # Show unique pages
            pages = set(c['page_title'] for c in chunks)
            print(f"Pages scraped: {len(pages)}")
            for page in list(pages)[:5]:
                page_chunks = [c for c in chunks if c['page_title'] == page]
                print(f"  - {page}: {len(page_chunks)} chunks")
        
    except FandomScraperError as e:
        print(f"Error: {e}")

def search_fandom_pages(wiki_name: str, query: str, limit: int = 1) -> List[str]:
    """
    Search Fandom wiki for pages matching the query.
    Returns list of page titles.
    """
    logger.info(f"Searching {wiki_name} for: {query}")
    
    # Try opensearch first (better for prefix matching)
    api_url = f"https://{wiki_name}.fandom.com/api.php"
    params = {
        'action': 'opensearch',
        'search': query,
        'limit': limit,
        'format': 'json'
    }
    
    try:
        response = requests.get(api_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        # opensearch returns [query, [titles], [descriptions], [urls]]
        if len(data) > 1 and data[1]:
            logger.info(f"Opensearch found: {data[1]}")
            return data[1]
            
        # Fallback to query action=query&list=search
        params = {
            'action': 'query',
            'list': 'search',
            'srsearch': query,
            'srlimit': limit,
            'format': 'json'
        }
        response = requests.get(api_url, params=params, timeout=10)
        data = response.json()
        
        if 'query' in data and 'search' in data['query']:
            results = [item['title'] for item in data['query']['search']]
            logger.info(f"Search found: {results}")
            return results
            
    except Exception as e:
        logger.warning(f"Search failed for {query}: {e}")
    
    return []
