"""
scraper.py - Article Text Extraction from URLs
===============================================
Scrapes and extracts clean article text from news URLs using:
  - newspaper3k (primary)
  - BeautifulSoup + requests (fallback)

Author: Fake News Detector AI
"""

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Attempt newspaper3k import (graceful fallback if not installed)
# ---------------------------------------------------------------------------
try:
    from newspaper import Article
    NEWSPAPER_AVAILABLE = True
except ImportError:
    NEWSPAPER_AVAILABLE = False


# ---------------------------------------------------------------------------
# User-agent header to avoid bot blocking
# ---------------------------------------------------------------------------
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# Primary scraper: newspaper3k
# ---------------------------------------------------------------------------
def scrape_with_newspaper(url: str) -> dict:
    """
    Extract article content using newspaper3k library.

    Args:
        url (str): Article URL

    Returns:
        dict: {title, text, authors, publish_date, success}
    """
    try:
        article = Article(url)
        article.download()
        article.parse()

        return {
            "title": article.title or "",
            "text": article.text or "",
            "authors": article.authors or [],
            "publish_date": str(article.publish_date) if article.publish_date else "",
            "success": True,
            "method": "newspaper3k"
        }
    except Exception as e:
        return {"success": False, "error": str(e), "method": "newspaper3k"}


# ---------------------------------------------------------------------------
# Fallback scraper: BeautifulSoup
# ---------------------------------------------------------------------------
def scrape_with_bs4(url: str) -> dict:
    """
    Fallback article extractor using BeautifulSoup + requests.

    Attempts to find article text in common HTML structures:
    <article>, <p> tags, etc.

    Args:
        url (str): Article URL

    Returns:
        dict: {title, text, success}
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove nav, footer, script, style tags
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
            tag.decompose()

        # Extract title
        title = ""
        title_tag = soup.find('title') or soup.find('h1')
        if title_tag:
            title = title_tag.get_text(strip=True)

        # Try to find article body
        article_body = soup.find('article')
        if article_body:
            paragraphs = article_body.find_all('p')
        else:
            # Fallback: grab all <p> tags
            paragraphs = soup.find_all('p')

        text = ' '.join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 30)

        if not text:
            # Last resort: all visible text
            text = soup.get_text(separator=' ', strip=True)

        return {
            "title": title,
            "text": text[:5000],  # Cap at 5000 chars to avoid noise
            "authors": [],
            "publish_date": "",
            "success": bool(text),
            "method": "bs4"
        }

    except requests.exceptions.Timeout:
        return {"success": False, "error": "Request timed out after 10 seconds.", "method": "bs4"}
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "Could not connect to URL. Check the link.", "method": "bs4"}
    except requests.exceptions.HTTPError as e:
        return {"success": False, "error": f"HTTP error: {e}", "method": "bs4"}
    except Exception as e:
        return {"success": False, "error": str(e), "method": "bs4"}


# ---------------------------------------------------------------------------
# Main scraper: tries newspaper3k first, then falls back to bs4
# ---------------------------------------------------------------------------
def scrape_article(url: str) -> dict:
    """
    Main entry point. Tries newspaper3k first, then BeautifulSoup fallback.

    Args:
        url (str): Full article URL (must start with http:// or https://)

    Returns:
        dict: {
            title (str),
            text (str),
            authors (list),
            publish_date (str),
            success (bool),
            error (str, if any),
            method (str)
        }
    """
    if not url or not url.startswith(('http://', 'https://')):
        return {
            "success": False,
            "error": "Invalid URL. Please include http:// or https://",
            "title": "",
            "text": ""
        }

    # Try newspaper3k first
    if NEWSPAPER_AVAILABLE:
        result = scrape_with_newspaper(url)
        if result["success"] and len(result.get("text", "")) > 100:
            return result

    # Fallback to BeautifulSoup
    result = scrape_with_bs4(url)
    return result


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_url = "https://www.bbc.com/news"
    result = scrape_article(test_url)
    print(f"Method: {result.get('method')}")
    print(f"Success: {result.get('success')}")
    print(f"Title: {result.get('title', '')[:80]}")
    print(f"Text preview: {result.get('text', '')[:200]}")
