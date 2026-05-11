"""
train_model.py - Real-Time API Based Training (No Dataset Needed!)
===================================================================
Instead of a static CSV dataset, this script:

  ✅ REAL news  → Fetches from trusted RSS feeds (Reuters, BBC, AP, NPR)
  🚨 FAKE news  → Fetches from known satire/misinformation RSS feeds
                  + Augments with pattern-based fake news generation

This means your model trains on LIVE internet data every run!

Run: python train_model.py

Author: Fake News Detector AI
"""

import os
import sys
import pickle
import time
import warnings
import re
import random
import requests
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              confusion_matrix, classification_report)

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from preprocess import preprocess_text

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_PATH      = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
METRICS_PATH    = os.path.join(BASE_DIR, "model_metrics.pkl")

# ---------------------------------------------------------------------------
# HTTP Headers
# ---------------------------------------------------------------------------
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ---------------------------------------------------------------------------
# ✅ TRUSTED (REAL) NEWS RSS FEEDS
# ---------------------------------------------------------------------------
REAL_NEWS_FEEDS = {
    "Reuters World":      "https://feeds.reuters.com/reuters/worldNews",
    "Reuters Business":   "https://feeds.reuters.com/reuters/businessNews",
    "BBC Top Stories":    "https://feeds.bbci.co.uk/news/rss.xml",
    "BBC World":          "https://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC Technology":     "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "NPR News":           "https://feeds.npr.org/1001/rss.xml",
    "NPR World":          "https://feeds.npr.org/1004/rss.xml",
    "Al Jazeera":         "https://www.aljazeera.com/xml/rss/all.xml",
    "The Guardian World": "https://www.theguardian.com/world/rss",
    "The Guardian Tech":  "https://www.theguardian.com/uk/technology/rss",
}

# ---------------------------------------------------------------------------
# 🚨 FAKE / SATIRE / MISINFORMATION RSS FEEDS
# ---------------------------------------------------------------------------
FAKE_NEWS_FEEDS = {
    "The Onion":       "https://www.theonion.com/rss",
    "ClickHole":       "https://www.clickhole.com/rss",
    "Babylon Bee":     "https://babylonbee.com/feed",
    "NewsBiscuit":     "https://www.newsbiscuit.com/feed/",
    "The Beaverton":   "https://www.thebeaverton.com/feed/",
    "Reductress":      "https://reductress.com/feed/",
}

# ---------------------------------------------------------------------------
# 🚨 Fake news AUGMENTATION templates
# ---------------------------------------------------------------------------
FAKE_TEMPLATES = [
    "SHOCKING: {topic} conspiracy exposed that mainstream media is covering up now",
    "BREAKING: Scientists discover {topic} miracle cure that doctors don't want you to know",
    "EXPOSED: The deep state secret about {topic} that they are desperately hiding from public",
    "UNBELIEVABLE: {topic} hoax revealed by whistleblower in bombshell leaked documents",
    "Wake up sheeple! The truth about {topic} that the Illuminati does not want revealed",
    "BANNED VIDEO: {topic} exposed by former CIA operative in shocking revelation tonight",
    "URGENT ALERT: {topic} cover-up by globalist elites finally exposed by brave insider",
    "SECRET: {topic} cure suppressed by big pharma for 30 years finally leaked online today",
    "MIRACLE: {topic} remedy that the government has been hiding is now finally revealed",
    "CENSORED: The shocking truth about {topic} that Facebook and Google are banning now",
    "BOMBSHELL: {topic} scandal that will bring down the entire corrupt establishment today",
    "They don't want you to know: {topic} truth finally exposed in this viral video",
    "EXCLUSIVE: Deep state plot involving {topic} uncovered by anonymous insider source",
    "BREAKING NEWS ALERT: {topic} false flag operation exposed by independent journalist",
    "SHOCKING CONFESSION: {topic} insider reveals massive cover-up and global conspiracy",
    "Scientists HATE him: local man discovers {topic} trick that cures everything naturally",
    "The {topic} hoax has finally been exposed and mainstream media is in total panic mode",
    "LEAKED: Government documents prove {topic} has been a lie for decades says whistleblower",
]

FAKE_TOPICS = [
    "vaccine", "election", "5G tower", "COVID", "climate change",
    "moon landing", "water supply", "chemtrail", "fluoride", "cryptocurrency",
    "microchip", "surveillance", "population control", "cancer cure",
    "free energy", "flat earth", "alien", "reptilian elite", "shadow government",
    "deep state", "mind control", "weather control", "food supply",
]

# ---------------------------------------------------------------------------
# RSS Fetcher
# ---------------------------------------------------------------------------
def fetch_rss(feed_name: str, url: str, label: int, max_items: int = 40) -> list:
    articles = []
    try:
        response = requests.get(url, headers=HEADERS, timeout=12)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        channel = root.find('channel')
        items = channel.findall('item') if channel else root.findall('.//{http://www.w3.org/2005/Atom}entry')

        for item in items[:max_items]:
            title = (
                item.findtext('title') or
                item.findtext('{http://www.w3.org/2005/Atom}title') or ""
            ).strip()
            description = (
                item.findtext('description') or
                item.findtext('{http://www.w3.org/2005/Atom}summary') or ""
            ).strip()
            description = re.sub(r'<[^>]+>', '', description).strip()
            combined = f"{title}. {description}".strip()
            if len(combined) > 30:
                articles.append({"text": combined, "label": label, "source": feed_name})

        print(f"   ✅ {feed_name}: {len(articles)} articles")
    except requests.exceptions.Timeout:
        print(f"   ⚠️  {feed_name}: Timeout")
    except requests.exceptions.ConnectionError:
        print(f"   ⚠️  {feed_name}: Connection error")
    except Exception as e:
        print(f"   ⚠️  {feed_name}: {str(e)[:60]}")
    return articles


def generate_fake_samples(count: int) -> list:
    samples = []
    for _ in range(count):
        template = random.choice(FAKE_TEMPLATES)
        topic = random.choice(FAKE_TOPICS)
        samples.append({"text": template.format(topic=topic), "label": 1, "source": "augmented"})
    return samples


# ---------------------------------------------------------------------------
# Fetch Real-Time Dataset
# ---------------------------------------------------------------------------
def fetch_realtime_dataset(min_per_class: int = 150) -> pd.DataFrame:
    all_articles = []

    print("\n📡 Fetching REAL news from trusted RSS sources...")
    for name, url in REAL_NEWS_FEEDS.items():
        articles = fetch_rss(name, url, label=0, max_items=40)
        all_articles.extend(articles)
        time.sleep(0.3)

    print("\n📡 Fetching FAKE/Satire news from known RSS sources...")
    for name, url in FAKE_NEWS_FEEDS.items():
        articles = fetch_rss(name, url, label=1, max_items=50)
        all_articles.extend(articles)
        time.sleep(0.3)

    real_count = len([a for a in all_articles if a['label'] == 0])
    fake_count = len([a for a in all_articles if a['label'] == 1])
    print(f"\n📊 Fetched: {real_count} real | {fake_count} fake (before augmentation)")

    # Augment fake if needed
    if fake_count < min_per_class:
        needed = min_per_class - fake_count
        print(f"🔧 Augmenting {needed} fake samples using sensationalist templates...")
        all_articles.extend(generate_fake_samples(needed))

    # Duplicate real if needed
    real_articles = [a for a in all_articles if a['label'] == 0]
    real_count = len(real_articles)
    if real_count < min_per_class:
        needed = min_per_class - real_count
        print(f"🔧 Duplicating {needed} real samples to balance dataset...")
        extras = (real_articles * ((needed // max(len(real_articles), 1)) + 2))[:needed]
        all_articles.extend(extras)

    df = pd.DataFrame(all_articles)
    df = df.drop_duplicates(subset='text').dropna(subset=['text'])
    df = df[df['text'].str.len() > 20]
    return df


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------
def train_and_evaluate():
    print("\n" + "="*60)
    print("🤖 FAKE NEWS DETECTOR — REAL-TIME API TRAINING")
    print("="*60)
    print("⚡ No dataset file needed — training on LIVE internet data!\n")

    df = fetch_realtime_dataset(min_per_class=150)
    real_n = (df['label'] == 0).sum()
    fake_n = (df['label'] == 1).sum()
    print(f"\n📊 Final Dataset: {len(df)} articles | ✅ Real: {real_n} | 🚨 Fake: {fake_n}")

    if len(df) < 50:
        print("❌ Not enough data. Check internet connection and retry.")
        return

    print("\n🔧 Preprocessing text...")
    df['cleaned'] = df['text'].apply(preprocess_text)
    df = df[df['cleaned'].str.len() > 5]
    print(f"   ✅ Preprocessed {len(df)} articles")

    X = df['cleaned'].values
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None
    )
    print(f"📂 Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n🔢 Building TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=15000, ngram_range=(1, 2),
        min_df=1, max_df=0.95, sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)
    print(f"   ✅ Vocabulary: {len(vectorizer.vocabulary_)} features")

    models = {
        "Logistic Regression":  LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Naive Bayes":          MultinomialNB(alpha=0.1),
        "Passive Aggressive":   PassiveAggressiveClassifier(max_iter=1000, C=0.5, random_state=42),
    }

    results = {}
    best_acc, best_name, best_model = 0, "", None

    print(f"\n🏋️  Training models...\n")
    print(f"{'Model':<28} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 70)

    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm   = confusion_matrix(y_test, y_pred)
        rep  = classification_report(y_test, y_pred, target_names=['Real','Fake'], output_dict=True)

        results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
                         "confusion_matrix": cm.tolist(), "classification_report": rep}
        print(f"{name:<28} {acc:>10.4f} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f}")

        if acc > best_acc:
            best_acc, best_name, best_model = acc, name, model

    print("-" * 70)
    print(f"\n🏆 Best Model: {best_name} (Accuracy: {best_acc*100:.2f}%)")

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(best_model, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)

    metrics_data = {
        "best_model_name": best_name, "best_accuracy": best_acc,
        "results": results, "vectorizer_features": len(vectorizer.vocabulary_),
        "train_size": len(X_train), "test_size": len(X_test),
        "data_source": "Real-Time RSS Feeds (Live Internet)",
        "real_count": int(real_n), "fake_count": int(fake_n),
    }
    with open(METRICS_PATH, 'wb') as f:
        pickle.dump(metrics_data, f)

    print(f"\n✅ Saved: model.pkl | vectorizer.pkl | model_metrics.pkl")
    print(f"🚀 Launch app: streamlit run app.py")
    print("="*60 + "\n")
    return metrics_data


if __name__ == "__main__":
    train_and_evaluate()
