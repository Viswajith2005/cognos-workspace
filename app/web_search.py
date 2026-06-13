from duckduckgo_search import DDGS
import logging
from .llm_client import generate_text

logger = logging.getLogger(__name__)

def refine_search_query(user_query: str) -> str:
    """
    Uses the LLM to extract a clean search query from the user's natural language input.
    """
    prompt = f"""
    You are a Search Query Optimizer.
    Convert the following user question into a concise, effective web search query.
    
    Rules:
    1. Remove conversational filler (e.g., "tell me about", "please").
    2. For broad/definition questions ("explain X"), append "overview" or "definition" to get high-level results.
    3. Return ONLY the search query string. No quotes.
    
    Examples:
    - "explain python" -> "python programming language overview"
    - "how to use list comprehension" -> "python list comprehension syntax"
    
    User Question: "{user_query}"
    Search Query:
    """
    try:
        # We use 'hybrid' mode config or just default
        cleaned_query = generate_text(prompt, mode="hybrid").strip().strip('"')
        return cleaned_query
    except Exception as e:
        logger.error(f"Query refinement failed: {e}")
        return user_query # Fallback

def search_web(query: str, max_results: int = 3) -> str:
    """
    Performs a web search using DuckDuckGo and returns a formatted string of results.
    First refines the query to ensure high releveance.
    """
    results_text = ""
    refined_query = refine_search_query(query)
    logger.info(f"Refined Web Search Query: '{query}' -> '{refined_query}'")
    
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(refined_query, max_results=max_results))
            
        if not results:
            return f"No relevant web search results found for '{refined_query}'."

        for i, res in enumerate(results):
            results_text += f"Source {i+1}: [{res.get('title', 'No Title')}]({res.get('href', '#')})\n"
            results_text += f"Snippet: {res.get('body', 'No snippet available')}\n\n"
            
        return results_text

    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return f"Web search failed: {str(e)}"

def scrape_url(url: str) -> str:
    """
    Scrapes the content of a URL using BeautifulSoup.
    Returns cleaned text.
    """
    import requests
    from bs4 import BeautifulSoup
    
    try:
        logger.info(f"Scraping URL: {url}")
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove unwanted elements
        for script in soup(["script", "style", "nav", "footer", "header", "aside"]):
            script.decompose()
            
        text = soup.get_text()
        
        # Clean text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return clean_text
        
    except Exception as e:
        logger.error(f"Scraping failed for {url}: {e}")
        return ""
