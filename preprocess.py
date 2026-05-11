"""
preprocess.py - NLP Preprocessing Pipeline
==========================================
Handles all text cleaning and preprocessing steps:
1. Lowercasing
2. Remove punctuation & special characters
3. Tokenization
4. Stopword removal
5. Lemmatization

Author: Fake News Detector AI
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------------------
# Download required NLTK data (runs once, silent if already present)
# ---------------------------------------------------------------------------
def download_nltk_data():
    """Download all required NLTK datasets silently."""
    packages = ['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'punkt_tab']
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

download_nltk_data()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUSPICIOUS_KEYWORDS = [
    "shocking", "unbelievable", "secret", "exposed", "conspiracy",
    "breaking", "exclusive", "bombshell", "cover-up", "coverup",
    "miracle", "hoax", "scam", "fraud", "fake", "lie", "lies",
    "banned", "censored", "they don't want you to know",
    "wake up", "sheeple", "illuminati", "deep state", "cabal",
    "mainstream media", "propaganda", "truth revealed",
    "scientists hate", "doctors don't want", "urgent", "alert",
]

# ---------------------------------------------------------------------------
# Core preprocessing function
# ---------------------------------------------------------------------------
def preprocess_text(text: str) -> str:
    """
    Full NLP preprocessing pipeline.

    Steps:
        1. Lowercase conversion
        2. URL & HTML removal
        3. Punctuation & special character removal
        4. Tokenization (split into words)
        5. Stopword removal
        6. Lemmatization (reduce to base word form)

    Args:
        text (str): Raw input text

    Returns:
        str: Cleaned, preprocessed text
    """
    if not text or not isinstance(text, str):
        return ""

    # Step 1 — Lowercase
    text = text.lower()

    # Step 2 — Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # Step 3 — Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Step 4 — Remove punctuation and special characters (keep spaces)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Step 5 — Tokenize
    tokens = word_tokenize(text)

    # Step 6 — Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]

    # Step 7 — Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return ' '.join(tokens)


def get_suspicious_keywords_found(text: str) -> list:
    """
    Scan text for suspicious sensationalist keywords commonly found in fake news.

    Args:
        text (str): Raw or lightly cleaned text

    Returns:
        list: Matched suspicious keywords found in the text
    """
    if not text:
        return []
    text_lower = text.lower()
    return [kw for kw in SUSPICIOUS_KEYWORDS if kw in text_lower]


def highlight_suspicious_text(text: str) -> str:
    """
    Return HTML-formatted text with suspicious keywords highlighted in red/bold.

    Args:
        text (str): Original article text

    Returns:
        str: HTML string with highlights applied
    """
    if not text:
        return ""

    highlighted = text
    for kw in SUSPICIOUS_KEYWORDS:
        pattern = re.compile(re.escape(kw), re.IGNORECASE)
        highlighted = pattern.sub(
            f'<mark style="background-color:#ff4b4b;color:white;padding:2px 4px;'
            f'border-radius:3px;font-weight:bold;">{kw.upper()}</mark>',
            highlighted
        )
    return highlighted


def get_word_frequency(text: str) -> dict:
    """
    Get word frequency dictionary from preprocessed text (for word cloud).

    Args:
        text (str): Raw text

    Returns:
        dict: {word: frequency}
    """
    cleaned = preprocess_text(text)
    if not cleaned:
        return {}
    words = cleaned.split()
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    return freq
