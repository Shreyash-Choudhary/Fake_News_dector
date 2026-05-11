"""
api_fetcher.py - Real-Time News API Integration
================================================
Fetches live news from:
  1. NewsAPI (https://newsapi.org) — Primary
  2. GNews API (https://gnews.io)  — Secondary
  3. Fallback: Scrape BBC/Reuters RSS feeds

All results are normalized into a standard format:
  [{"title": ..., "description": ..., "url": ..., "source": ..., "published_at": ...}]

Author: Fake News Detector AI
"""

import requests
import xml.etree.ElementTree as ET
from datetime import datetime

# ---------------------------------------------------------------------------
# RSS fallback feeds (no API key needed)
# ---------------------------------------------------------------------------
RSS_FEEDS = {
    "BBC News": "http://feeds.bbci.co.uk/news/rss.xml",
    "Reuters":  "https://feeds.reuters.com/reuters/topNews",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; FakeNewsDetector/1.0)"
}


# ---------------------------------------------------------------------------
# Helper: Normalize article dict
# ---------------------------------------------------------------------------
def _normalize(title="", description="", url="", source="", published_at="") -> dict:
    return {
        "title": title or "No title",
        "description": description or "",
        "url": url or "",
        "source": source or "Unknown",
        "published_at": published_at or "",
        "full_text": f"{title}. {description}".strip()
    }


# ---------------------------------------------------------------------------
# 1. NewsAPI
# ---------------------------------------------------------------------------
def fetch_from_newsapi(api_key: str, query: str = "latest", category: str = "general",
                        country: str = "us", page_size: int = 20) -> list:
    """
    Fetch top headlines from NewsAPI.org.

    Args:
        api_key (str): Your NewsAPI key from https://newsapi.org
        query (str): Search query (default 'latest')
        category (str): Category: general, business, technology, science, health, sports
        country (str): Country code (us, gb, in, etc.)
        page_size (int): Number of articles to fetch (max 100 on free plan)

    Returns:
        list of normalized article dicts
    """
    if not api_key or api_key == "YOUR_NEWSAPI_KEY":
        return []

    try:
        # Top headlines endpoint
        url = "https://newsapi.org/v2/top-headlines"
        params = {
            "apiKey": api_key,
            "country": country,
            "category": category,
            "pageSize": page_size,
        }
        if query and query != "latest":
            params["q"] = query

        response = requests.get(url, params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("status") != "ok":
            return []

        articles = []
        for art in data.get("articles", []):
            articles.append(_normalize(
                title=art.get("title", ""),
                description=art.get("description", "") or art.get("content", ""),
                url=art.get("url", ""),
                source=art.get("source", {}).get("name", "NewsAPI"),
                published_at=art.get("publishedAt", "")
            ))
        return articles

    except requests.exceptions.HTTPError as e:
        print(f"[NewsAPI] HTTP error: {e}")
        return []
    except Exception as e:
        print(f"[NewsAPI] Error: {e}")
        return []


def search_newsapi(api_key: str, query: str, page_size: int = 20) -> list:
    """
    Search news articles by keyword using NewsAPI everything endpoint.

    Args:
        api_key (str): NewsAPI key
        query (str): Search keyword
        page_size (int): Number of results

    Returns:
        list of normalized article dicts
    """
    if not api_key or api_key == "YOUR_NEWSAPI_KEY":
        return []

    try:
        url = "https://newsapi.org/v2/everything"
        params = {
            "apiKey": api_key,
            "q": query,
            "pageSize": page_size,
            "sortBy": "publishedAt",
            "language": "en"
        }
        response = requests.get(url, params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("status") != "ok":
            return []

        articles = []
        for art in data.get("articles", []):
            articles.append(_normalize(
                title=art.get("title", ""),
                description=art.get("description", "") or art.get("content", ""),
                url=art.get("url", ""),
                source=art.get("source", {}).get("name", "NewsAPI"),
                published_at=art.get("publishedAt", "")
            ))
        return articles

    except Exception as e:
        print(f"[NewsAPI Search] Error: {e}")
        return []


# ---------------------------------------------------------------------------
# 2. GNews API
# ---------------------------------------------------------------------------
def fetch_from_gnews(api_key: str, query: str = "breaking news",
                      lang: str = "en", max_results: int = 10) -> list:
    """
    Fetch news from GNews API (https://gnews.io).

    Args:
        api_key (str): Your GNews API key
        query (str): Search query
        lang (str): Language code
        max_results (int): Max articles (free plan: 10/request)

    Returns:
        list of normalized article dicts
    """
    if not api_key or api_key == "YOUR_GNEWS_KEY":
        return []

    try:
        url = "https://gnews.io/api/v4/search"
        params = {
            "token": api_key,
            "q": query,
            "lang": lang,
            "max": max_results
        }
        response = requests.get(url, params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()

        articles = []
        for art in data.get("articles", []):
            articles.append(_normalize(
                title=art.get("title", ""),
                description=art.get("description", ""),
                url=art.get("url", ""),
                source=art.get("source", {}).get("name", "GNews"),
                published_at=art.get("publishedAt", "")
            ))
        return articles

    except Exception as e:
        print(f"[GNews] Error: {e}")
        return []


# ---------------------------------------------------------------------------
# 3. RSS Fallback (no API key)
# ---------------------------------------------------------------------------
def fetch_from_rss(feed_name: str = "BBC News", max_items: int = 15) -> list:
    """
    Fetch news from public RSS feeds (no API key required).
    Great fallback when no API key is provided.

    Args:
        feed_name (str): Key from RSS_FEEDS dict
        max_items (int): Max articles to return

    Returns:
        list of normalized article dicts
    """
    feed_url = RSS_FEEDS.get(feed_name, RSS_FEEDS["BBC News"])

    try:
        response = requests.get(feed_url, headers=HEADERS, timeout=10)
        response.raise_for_status()

        root = ET.fromstring(response.content)
        channel = root.find('channel')
        if channel is None:
            # Try Atom format
            items = root.findall('.//{http://www.w3.org/2005/Atom}entry')
        else:
            items = channel.findall('item')

        articles = []
        for item in items[:max_items]:
            # RSS format
            title = item.findtext('title') or item.findtext('{http://www.w3.org/2005/Atom}title') or ""
            description = item.findtext('description') or item.findtext('{http://www.w3.org/2005/Atom}summary') or ""
            link = item.findtext('link') or item.findtext('{http://www.w3.org/2005/Atom}id') or ""
            pub_date = item.findtext('pubDate') or item.findtext('{http://www.w3.org/2005/Atom}updated') or ""

            # Clean HTML from description
            if description:
                import re
                description = re.sub(r'<[^>]+>', '', description).strip()

            articles.append(_normalize(
                title=title.strip(),
                description=description[:300],
                url=link.strip(),
                source=feed_name,
                published_at=pub_date
            ))

        return articles

    except Exception as e:
        print(f"[RSS:{feed_name}] Error: {e}")
        return []


# ---------------------------------------------------------------------------
# Master fetch function (tries all sources)
# ---------------------------------------------------------------------------
def fetch_live_news(newsapi_key: str = "", gnews_key: str = "",
                     query: str = "latest", category: str = "general",
                     max_results: int = 15, rss_source: str = "BBC News") -> dict:
    """
    Master news fetcher. Tries APIs in order, falls back to RSS.

    Priority:
        1. NewsAPI (if key provided)
        2. GNews (if key provided)
        3. RSS feeds (always available, no key needed)

    Args:
        newsapi_key (str): NewsAPI.org key
        gnews_key (str): GNews.io key
        query (str): Search/topic query
        category (str): News category
        max_results (int): Max articles
        rss_source (str): RSS source name for fallback

    Returns:
        dict: {articles: [...], source: str, count: int, error: str}
    """
    # Try NewsAPI first
    if newsapi_key and newsapi_key not in ("", "YOUR_NEWSAPI_KEY"):
        articles = fetch_from_newsapi(newsapi_key, query=query, category=category, page_size=max_results)
        if articles:
            return {"articles": articles, "source": "NewsAPI", "count": len(articles), "error": ""}

    # Try GNews
    if gnews_key and gnews_key not in ("", "YOUR_GNEWS_KEY"):
        articles = fetch_from_gnews(gnews_key, query=query, max_results=max_results)
        if articles:
            return {"articles": articles, "source": "GNews", "count": len(articles), "error": ""}

    # Fallback: RSS
    articles = fetch_from_rss(rss_source, max_items=max_results)
    if articles:
        return {"articles": articles, "source": f"RSS ({rss_source})", "count": len(articles), "error": ""}

    return {
        "articles": [],
        "source": "None",
        "count": 0,
        "error": "Could not fetch news. Check API keys or internet connection."
    }


def get_available_rss_sources() -> list:
    """Return list of available RSS source names."""
    return list(RSS_FEEDS.keys())


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing RSS fallback (no API key needed)...")
    result = fetch_live_news(rss_source="BBC News", max_results=5)
    print(f"Source: {result['source']}")
    print(f"Count: {result['count']}")
    for art in result['articles'][:3]:
        print(f"  - {art['title'][:70]}")
