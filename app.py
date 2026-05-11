"""
app.py - Fake News Detector AI — Streamlit Application
=======================================================
Main entry point for the Streamlit web UI.

Features:
  1. Manual Input     — Paste headline/article text
  2. URL Detection    — Scrape and classify any news URL
  3. Live News Feed   — Fetch & classify real-time news
  4. Model Dashboard  — Accuracy, confusion matrix, metrics

Run: streamlit run app.py

Author: Fake News Detector AI
"""

import os
import sys
import pickle
import warnings
import time

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Add project root to path
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from preprocess import preprocess_text, get_suspicious_keywords_found, highlight_suspicious_text, get_word_frequency
from scraper import scrape_article
from api_fetcher import fetch_live_news, get_available_rss_sources

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fake News Detector AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --fake-color: #ff4b4b;
        --real-color: #00c851;
        --warning-color: #ffa500;
        --bg-dark: #0e1117;
        --card-bg: #1a1d24;
        --border: #2d3139;
    }

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #1a1d24 0%, #0e1117 100%);
        border: 1px solid #2d3139;
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }

    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at center, rgba(255,75,75,0.05) 0%, transparent 60%);
        pointer-events: none;
    }

    .result-card {
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 2px solid;
        text-align: center;
    }

    .result-fake {
        background: linear-gradient(135deg, rgba(255,75,75,0.15), rgba(255,75,75,0.05));
        border-color: #ff4b4b;
        color: #ff4b4b;
    }

    .result-real {
        background: linear-gradient(135deg, rgba(0,200,81,0.15), rgba(0,200,81,0.05));
        border-color: #00c851;
        color: #00c851;
    }

    .verdict-text {
        font-size: 2.5rem;
        font-weight: 700;
        letter-spacing: 4px;
        font-family: 'JetBrains Mono', monospace;
    }

    .confidence-label {
        font-size: 0.9rem;
        opacity: 0.7;
        margin-top: 0.5rem;
    }

    .keyword-chip {
        display: inline-block;
        background: rgba(255,75,75,0.2);
        border: 1px solid #ff4b4b;
        color: #ff4b4b;
        border-radius: 20px;
        padding: 3px 12px;
        margin: 3px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    .news-card {
        background: #1a1d24;
        border: 1px solid #2d3139;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: border-color 0.2s;
    }

    .news-card:hover {
        border-color: #ff4b4b;
    }

    .news-fake { border-left: 4px solid #ff4b4b !important; }
    .news-real { border-left: 4px solid #00c851 !important; }

    .metric-card {
        background: #1a1d24;
        border: 1px solid #2d3139;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        color: #ff4b4b;
    }

    .metric-label {
        font-size: 0.8rem;
        color: #8b8fa8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stButton > button {
        background: linear-gradient(135deg, #ff4b4b, #cc0000);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1rem;
        padding: 0.6rem 2rem;
        transition: all 0.2s;
        width: 100%;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(255,75,75,0.4);
    }

    .sidebar-title {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #8b8fa8;
        margin-bottom: 0.5rem;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #2d3139;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Load Model & Vectorizer
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load saved model and vectorizer from disk."""
    model_path = os.path.join(BASE_DIR, "model.pkl")
    vec_path = os.path.join(BASE_DIR, "vectorizer.pkl")

    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        return None, None

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vec_path, 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


@st.cache_data
def load_metrics():
    """Load model training metrics."""
    metrics_path = os.path.join(BASE_DIR, "model_metrics.pkl")
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, 'rb') as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Prediction Engine
# ---------------------------------------------------------------------------
def predict_news(text: str, model, vectorizer) -> dict:
    """
    Run the full prediction pipeline on a text.

    Args:
        text (str): Raw article text
        model: Trained sklearn classifier
        vectorizer: Fitted TF-IDF vectorizer

    Returns:
        dict: {label, confidence, fake_prob, real_prob, keywords, top_features}
    """
    if not text or len(text.strip()) < 10:
        return {"error": "Text too short to analyze. Please provide more content."}

    # Preprocess
    cleaned = preprocess_text(text)
    if not cleaned:
        return {"error": "Could not extract meaningful text after preprocessing."}

    # Vectorize
    tfidf_vec = vectorizer.transform([cleaned])

    # Predict
    prediction = model.predict(tfidf_vec)[0]

    # Get probability/confidence
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(tfidf_vec)[0]
        fake_prob = proba[1] if len(proba) > 1 else (1 - proba[0])
        real_prob = proba[0]
        confidence = max(proba)
    elif hasattr(model, 'decision_function'):
        decision = model.decision_function(tfidf_vec)[0]
        # Convert decision score to pseudo-probability via sigmoid
        fake_prob = float(1 / (1 + np.exp(-decision)))
        real_prob = 1 - fake_prob
        confidence = max(fake_prob, real_prob)
    else:
        fake_prob = float(prediction)
        real_prob = 1 - fake_prob
        confidence = 0.75  # Default

    label = "FAKE" if prediction == 1 else "REAL"

    # Suspicious keywords
    keywords = get_suspicious_keywords_found(text)

    # Top influencing TF-IDF features
    top_features = []
    try:
        feature_names = vectorizer.get_feature_names_out()
        tfidf_scores = tfidf_vec.toarray()[0]
        top_indices = tfidf_scores.argsort()[-15:][::-1]
        top_features = [(feature_names[i], float(tfidf_scores[i]))
                        for i in top_indices if tfidf_scores[i] > 0]
    except Exception:
        pass

    return {
        "label": label,
        "confidence": float(confidence),
        "fake_prob": float(fake_prob),
        "real_prob": float(real_prob),
        "keywords": keywords,
        "top_features": top_features,
        "cleaned_text": cleaned,
        "word_count": len(text.split()),
        "error": None
    }


# ---------------------------------------------------------------------------
# UI Components
# ---------------------------------------------------------------------------
def render_header():
    st.markdown("""
    <div class="main-header">
        <div style="font-size:3.5rem; margin-bottom:0.3rem;">🔍</div>
        <h1 style="font-size:2.2rem; font-weight:700; margin:0; letter-spacing:2px;">
            FAKE NEWS DETECTOR AI
        </h1>
        <p style="color:#8b8fa8; margin:0.5rem 0 0; font-size:0.95rem;">
            Real-time news classification using NLP + Machine Learning
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_result_card(result: dict, text: str = ""):
    """Display prediction result card."""
    if result.get("error"):
        st.error(f"❌ {result['error']}")
        return

    label = result["label"]
    confidence = result["confidence"]
    fake_prob = result["fake_prob"]
    real_prob = result["real_prob"]
    keywords = result.get("keywords", [])
    top_features = result.get("top_features", [])

    is_fake = label == "FAKE"
    card_class = "result-fake" if is_fake else "result-real"
    emoji = "🚨" if is_fake else "✅"

    st.markdown(f"""
    <div class="result-card {card_class}">
        <div style="font-size:2rem;">{emoji}</div>
        <div class="verdict-text">{label}</div>
        <div class="confidence-label">Confidence: {confidence*100:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

    # Probability bars
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🔴 Fake Probability**")
        st.progress(fake_prob)
        st.caption(f"{fake_prob*100:.1f}%")
    with col2:
        st.markdown("**🟢 Real Probability**")
        st.progress(real_prob)
        st.caption(f"{real_prob*100:.1f}%")

    # Suspicious keywords
    if keywords:
        st.markdown("---")
        st.markdown("**⚠️ Suspicious Keywords Detected:**")
        chips = " ".join([f'<span class="keyword-chip">⚡ {kw}</span>' for kw in keywords])
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.success("✅ No suspicious sensationalist keywords found")

    # Top influencing words
    if top_features:
        with st.expander("🧠 Explainability — Top Influencing Words"):
            feat_df = pd.DataFrame(top_features, columns=["Word/Phrase", "TF-IDF Score"])
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

            # Bar chart
            fig, ax = plt.subplots(figsize=(8, 4), facecolor='#1a1d24')
            ax.set_facecolor('#1a1d24')
            words = [f[0] for f in top_features[:10]]
            scores = [f[1] for f in top_features[:10]]
            colors = ['#ff4b4b' if is_fake else '#00c851'] * len(words)
            bars = ax.barh(words[::-1], scores[::-1], color=colors, alpha=0.8)
            ax.set_xlabel("TF-IDF Score", color='white')
            ax.set_title("Top Influencing Words", color='white', pad=10)
            ax.tick_params(colors='white')
            ax.spines['bottom'].set_color('#2d3139')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#2d3139')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    # Word cloud
    if text and len(text) > 50:
        with st.expander("☁️ Word Cloud"):
            try:
                from wordcloud import WordCloud
                wc = WordCloud(
                    width=800, height=300,
                    background_color='#0e1117',
                    colormap='Reds' if is_fake else 'Greens',
                    max_words=80,
                    collocations=False
                ).generate(result.get("cleaned_text", text))
                fig_wc, ax_wc = plt.subplots(figsize=(10, 4), facecolor='#0e1117')
                ax_wc.imshow(wc, interpolation='bilinear')
                ax_wc.axis('off')
                plt.tight_layout(pad=0)
                st.pyplot(fig_wc)
                plt.close()
            except ImportError:
                st.info("Install `wordcloud` library for word cloud visualization.")
            except Exception as e:
                st.info(f"Could not generate word cloud: {e}")

    # Highlighted text
    if text and len(text) > 20:
        with st.expander("📝 Highlighted Text Analysis"):
            highlighted = highlight_suspicious_text(text[:2000])
            st.markdown(
                f'<div style="background:#1a1d24;padding:1rem;border-radius:8px;'
                f'border:1px solid #2d3139;line-height:1.8;">{highlighted}</div>',
                unsafe_allow_html=True
            )


def render_news_feed_card(article: dict, result: dict, idx: int):
    """Display a single news feed card with prediction."""
    label = result.get("label", "UNKNOWN")
    confidence = result.get("confidence", 0)
    is_fake = label == "FAKE"

    border_color = "#ff4b4b" if is_fake else "#00c851"
    emoji = "🚨" if is_fake else "✅"
    badge_style = f"background:{'rgba(255,75,75,0.2)' if is_fake else 'rgba(0,200,81,0.2)'}; color:{border_color}; border:1px solid {border_color}; padding:2px 10px; border-radius:12px; font-size:0.8rem; font-weight:600;"

    with st.container():
        st.markdown(f"""
        <div class="news-card {'news-fake' if is_fake else 'news-real'}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;">
                <div style="flex:1;">
                    <div style="font-weight:600;font-size:0.95rem;margin-bottom:0.3rem;">
                        {article.get('title', 'No title')[:120]}
                    </div>
                    <div style="color:#8b8fa8;font-size:0.8rem;">
                        📰 {article.get('source','Unknown')} &nbsp;|&nbsp; 🕐 {article.get('published_at','')[:10]}
                    </div>
                </div>
                <div style="text-align:center;min-width:80px;">
                    <div style="{badge_style}">{emoji} {label}</div>
                    <div style="color:#8b8fa8;font-size:0.75rem;margin-top:4px;">{confidence*100:.0f}%</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown('<p class="sidebar-title">Navigation</p>', unsafe_allow_html=True)
        page = st.radio(
            "Select Mode",
            ["🖊️ Manual Input", "🔗 URL Detection", "📡 Live News Feed", "📊 Model Dashboard"],
            label_visibility="collapsed"
        )

        st.markdown("---")
        st.markdown('<p class="sidebar-title">API Configuration</p>', unsafe_allow_html=True)

        newsapi_key = st.text_input(
            "NewsAPI Key",
            type="password",
            placeholder="Get free key: newsapi.org",
            help="Free key from https://newsapi.org — 100 requests/day"
        )
        gnews_key = st.text_input(
            "GNews API Key",
            type="password",
            placeholder="Get free key: gnews.io",
            help="Free key from https://gnews.io — 100 requests/day"
        )

        st.caption("💡 Without API keys, the app uses RSS feeds (BBC, Reuters, Al Jazeera) — no signup needed!")

        st.markdown("---")
        st.markdown('<p class="sidebar-title">About</p>', unsafe_allow_html=True)
        st.caption("Built with Streamlit + Scikit-learn + NLTK. Uses NLP + TF-IDF + ML for classification.")

        # Model status
        model, vectorizer = load_model()
        if model:
            st.success("✅ Model loaded")
        else:
            st.error("❌ Model not found\nRun: `python train_model.py`")

    return page, newsapi_key, gnews_key


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_manual_input(model, vectorizer):
    st.markdown("### 🖊️ Manual Input")
    st.caption("Paste a headline or full article text to analyze")

    col1, col2 = st.columns([2, 1])
    with col1:
        headline = st.text_input(
            "News Headline",
            placeholder="e.g., Scientists discover shocking new cure that doctors don't want you to know..."
        )
        article_text = st.text_area(
            "Article Text (optional, improves accuracy)",
            height=200,
            placeholder="Paste the full article content here..."
        )

    with col2:
        st.markdown("**How it works:**")
        st.markdown("""
        1. 🔡 Text is lowercased & cleaned
        2. 🚫 Stop words removed
        3. 📝 Words lemmatized
        4. 🔢 TF-IDF vectorized
        5. 🤖 ML model classifies
        6. 📊 Confidence scored
        """)

    if st.button("🔍 Analyze Article", key="analyze_manual"):
        combined = f"{headline} {article_text}".strip()
        if not combined or len(combined) < 10:
            st.warning("⚠️ Please enter at least a headline to analyze.")
            return

        with st.spinner("Analyzing..."):
            time.sleep(0.3)  # Brief pause for UX
            result = predict_news(combined, model, vectorizer)

        render_result_card(result, combined)


def page_url_detection(model, vectorizer):
    st.markdown("### 🔗 URL Detection")
    st.caption("Paste any news article URL — we'll scrape and classify it automatically")

    url = st.text_input(
        "Article URL",
        placeholder="https://www.example-news.com/article/..."
    )

    if st.button("🔍 Fetch & Analyze URL", key="analyze_url"):
        if not url or not url.startswith(('http://', 'https://')):
            st.warning("⚠️ Please enter a valid URL starting with http:// or https://")
            return

        with st.spinner("Scraping article..."):
            scrape_result = scrape_article(url)

        if not scrape_result.get("success"):
            st.error(f"❌ Could not scrape article: {scrape_result.get('error', 'Unknown error')}")
            st.info("💡 Try pasting the article text directly in Manual Input mode.")
            return

        title = scrape_result.get("title", "")
        text = scrape_result.get("text", "")
        combined = f"{title} {text}".strip()

        if not combined or len(combined) < 30:
            st.error("❌ Could not extract enough text from the URL.")
            return

        st.info(f"📰 **Scraped:** {title[:100]}  |  **Method:** {scrape_result.get('method', 'unknown')}  |  **Words:** {len(combined.split())}")

        with st.spinner("Classifying..."):
            result = predict_news(combined, model, vectorizer)

        render_result_card(result, combined)


def page_live_news(model, vectorizer, newsapi_key, gnews_key):
    st.markdown("### 📡 Live News Feed")
    st.caption("Fetch real-time news and classify all articles automatically")

    col1, col2, col3 = st.columns(3)
    with col1:
        rss_source = st.selectbox("RSS Source (no key needed)", get_available_rss_sources())
    with col2:
        category = st.selectbox("Category (NewsAPI)", ["general", "technology", "business", "health", "science", "sports"])
    with col3:
        max_articles = st.slider("Max Articles", 5, 30, 15)

    search_query = st.text_input("Search Query (optional)", placeholder="e.g., climate change, elections...")

    if st.button("📡 Fetch & Classify Live News", key="fetch_news"):
        with st.spinner("Fetching live news..."):
            query = search_query if search_query else category
            news_result = fetch_live_news(
                newsapi_key=newsapi_key,
                gnews_key=gnews_key,
                query=query,
                category=category,
                max_results=max_articles,
                rss_source=rss_source
            )

        if news_result.get("error") and not news_result.get("articles"):
            st.error(f"❌ {news_result['error']}")
            return

        articles = news_result.get("articles", [])
        source_label = news_result.get("source", "Unknown")

        st.success(f"✅ Fetched **{len(articles)}** articles from **{source_label}**")

        # Classify all articles
        fake_count = 0
        real_count = 0
        results_list = []

        progress_bar = st.progress(0)
        for i, article in enumerate(articles):
            text = article.get("full_text", "") or article.get("title", "")
            result = predict_news(text, model, vectorizer)
            if result.get("label") == "FAKE":
                fake_count += 1
            else:
                real_count += 1
            results_list.append((article, result))
            progress_bar.progress((i + 1) / len(articles))

        progress_bar.empty()

        # Summary metrics
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#8b8fa8;">{len(articles)}</div>
                <div class="metric-label">Total Articles</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#ff4b4b;">{fake_count}</div>
                <div class="metric-label">Flagged Fake</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#00c851;">{real_count}</div>
                <div class="metric-label">Classified Real</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # Filter
        filter_col1, filter_col2 = st.columns([2, 1])
        with filter_col1:
            filter_by = st.radio("Filter by:", ["All", "🚨 Fake Only", "✅ Real Only"], horizontal=True)

        # Display articles
        for article, result in results_list:
            label = result.get("label", "UNKNOWN")
            if filter_by == "🚨 Fake Only" and label != "FAKE":
                continue
            if filter_by == "✅ Real Only" and label != "REAL":
                continue
            render_news_feed_card(article, result, 0)


def page_model_dashboard():
    st.markdown("### 📊 Model Performance Dashboard")
    st.caption("Training metrics and evaluation results for the deployed ML model")

    metrics = load_metrics()
    model, vectorizer = load_model()

    if not metrics:
        st.warning("⚠️ Model metrics not found. Run `python train_model.py` first.")
        st.code("python train_model.py", language="bash")
        return

    # Best model banner
    best_name = metrics.get("best_model_name", "Unknown")
    best_acc = metrics.get("best_accuracy", 0)

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(255,75,75,0.2),rgba(255,75,75,0.05));
                border:1px solid #ff4b4b;border-radius:12px;padding:1.5rem;text-align:center;margin-bottom:1.5rem;">
        <div style="font-size:1.1rem;color:#8b8fa8;">🏆 Best Model</div>
        <div style="font-size:2rem;font-weight:700;color:white;">{best_name}</div>
        <div style="font-size:1.5rem;color:#ff4b4b;font-family:'JetBrains Mono',monospace;">{best_acc*100:.2f}% Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

    # Dataset info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{metrics.get('train_size',0)}</div>
            <div class="metric-label">Training Samples</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{metrics.get('test_size',0)}</div>
            <div class="metric-label">Test Samples</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{metrics.get('vectorizer_features',0):,}</div>
            <div class="metric-label">TF-IDF Features</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Compare all models
    st.markdown("#### 🤖 Model Comparison")
    results = metrics.get("results", {})

    if results:
        rows = []
        for name, r in results.items():
            rows.append({
                "Model": name,
                "Accuracy": f"{r['accuracy']*100:.2f}%",
                "Precision": f"{r['precision']*100:.2f}%",
                "Recall": f"{r['recall']*100:.2f}%",
                "F1 Score": f"{r['f1']*100:.2f}%",
                "Best": "🏆" if name == best_name else ""
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Confusion matrix for best model
        if best_name in results:
            cm_data = results[best_name].get("confusion_matrix", [])
            if cm_data:
                st.markdown("#### 🎯 Confusion Matrix (Best Model)")
                cm = np.array(cm_data)
                fig, ax = plt.subplots(figsize=(5, 4), facecolor='#1a1d24')
                ax.set_facecolor('#1a1d24')
                im = ax.imshow(cm, cmap='Reds', aspect='auto')
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                ax.set_xticklabels(['Real', 'Fake'], color='white')
                ax.set_yticklabels(['Real', 'Fake'], color='white')
                ax.set_xlabel("Predicted", color='white')
                ax.set_ylabel("Actual", color='white')
                ax.set_title(f"Confusion Matrix — {best_name}", color='white')
                for i in range(2):
                    for j in range(2):
                        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                                color='white', fontsize=14, fontweight='bold')
                plt.colorbar(im, ax=ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        # Classification report for best
        if best_name in results:
            report = results[best_name].get("classification_report", {})
            if report:
                st.markdown("#### 📋 Classification Report (Best Model)")
                report_rows = []
                for cls in ['Real', 'Fake']:
                    cls_lower = cls.lower()
                    if cls_lower in report:
                        r = report[cls_lower]
                        report_rows.append({
                            "Class": cls,
                            "Precision": f"{r.get('precision',0)*100:.2f}%",
                            "Recall": f"{r.get('recall',0)*100:.2f}%",
                            "F1-Score": f"{r.get('f1-score',0)*100:.2f}%",
                            "Support": int(r.get('support', 0))
                        })
                if report_rows:
                    st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------------------------
def main():
    render_header()
    page, newsapi_key, gnews_key = render_sidebar()
    model, vectorizer = load_model()

    if model is None and page != "📊 Model Dashboard":
        st.error("""
        ❌ **Model not found!**

        You need to train the model first. Run this command in your terminal:
        ```bash
        python train_model.py
        ```
        This will download training data and save `model.pkl` + `vectorizer.pkl`.
        """)
        st.stop()

    if page == "🖊️ Manual Input":
        page_manual_input(model, vectorizer)
    elif page == "🔗 URL Detection":
        page_url_detection(model, vectorizer)
    elif page == "📡 Live News Feed":
        page_live_news(model, vectorizer, newsapi_key, gnews_key)
    elif page == "📊 Model Dashboard":
        page_model_dashboard()


if __name__ == "__main__":
    main()
