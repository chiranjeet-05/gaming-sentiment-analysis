# app/streamlit_app_dashboard_upgraded.py
import streamlit as st, traceback, sys
st.set_page_config(layout="wide", page_title="Debugging...")

try:
    # --- existing imports and heavy work go inside this try block ---
    import os, io, math, json, pandas as pd, numpy as np, matplotlib.pyplot as plt
    from wordcloud import WordCloud, STOPWORDS
    import plotly.graph_objects as go
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    from torch.nn.functional import softmax
    from youtube_comment_downloader import YoutubeCommentDownloader
    import requests
    from datetime import datetime
    # ... rest of your app file follows unchanged ...
except Exception as e:
    st.title("App failed to start — debug info below")
    st.error(str(e))
    st.text("Traceback:")
    st.text(traceback.format_exc())
    # Also print sys.path to spot path issues
    st.write("sys.path (first 8 entries):", sys.path[:8])
    raise
import os
import io
import time
import json
import math
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
import plotly.graph_objects as go
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from torch.nn.functional import softmax
from youtube_comment_downloader import YoutubeCommentDownloader
import requests
from datetime import datetime

# YouTube search (no API key)
try:
    from youtubesearchpython import VideosSearch
    YTSEARCH_AVAILABLE = True
except Exception:
    YTSEARCH_AVAILABLE = False

st.set_page_config(layout="wide", page_title="Gaming Sentiment — Upgraded")

# ---------------- Config ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # app/
MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "models", "distilbert_5class"))
LABEL_NAMES = ["Strongly Negative", "Negative", "Neutral", "Positive", "Strongly Positive"]
LABEL_COLORS = ["#b30000", "#ff7f0e", "#9e9e9e", "#2ca02c", "#2ca852"]

# ---------------- Utilities ----------------
@st.cache_resource
def load_model_and_tokenizer(model_dir):
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model folder not found: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    model.eval()
    return tokenizer, model

def batch_predict(texts, tokenizer, model, batch_size=32, device="cpu"):
    preds = []
    probs_all = []
    model.to(device)
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = softmax(logits, dim=-1).cpu().numpy()
        preds.extend(np.argmax(probs, axis=1).tolist())
        probs_all.extend(probs.tolist())
    return preds, np.array(probs_all)

def compute_weighted_score(counts):
    weights = np.array([-2, -1, 0, 1, 2])
    total = sum(counts)
    if total == 0:
        return 50.0
    # map values to 0-100 scale where 50 is neutral
    raw = np.dot(weights, counts) / (2 * total)  # range -1..1
    return (raw + 1) * 50

def make_wordcloud(texts, max_words=100):
    if not texts:
        return None
    stopwords = set(STOPWORDS)
    wc = WordCloud(width=600, height=300, background_color="white", stopwords=stopwords, max_words=max_words)
    wc.generate(" ".join(texts))
    return wc

def fetch_youtube_comments(video_url, limit=200):
    downloader = YoutubeCommentDownloader()
    comments = []
    try:
        for i, c in enumerate(downloader.get_comments_from_url(video_url)):
            if i >= limit:
                break
            text = c.get("text", "").strip()
            if text:
                comments.append(text)
    except Exception as e:
        st.warning(f"YouTube fetch error for {video_url}: {e}")
    return comments

def fetch_steam_reviews(app_id, limit=200):
    reviews = []
    url = f"https://store.steampowered.com/appreviews/{app_id}?json=1&filter=recent&language=all&purchase_type=all"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json()
        for i, rev in enumerate(data.get("reviews", [])):
            if i >= limit:
                break
            text = rev.get("review", "").strip()
            if text:
                reviews.append(text)
    except Exception as e:
        st.warning("Steam fetch error: " + str(e))
    return reviews

# ---------- YouTube search + multi-video comment fetch ----------
# Replace youtubesearchpython-based search with yt-dlp search (more reliable)
from yt_dlp import YoutubeDL

def search_top_youtube_videos(query, max_videos=10):
    """
    Use yt-dlp to search YouTube and return top video URLs.
    This avoids youtubesearchpython and works without API keys.
    """
    # yt-dlp "ytsearchN:" supports searching; we ask for max_videos results.
    search_query = f"ytsearch{max_videos}:{query}"
    ydl_opts = {
        "quiet": True,
        "skip_download": True,
        "extract_flat": True,   # only metadata (no full download)
        "cachedir": False
    }
    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(search_query, download=False)
            # info['entries'] is a list of video metadata (may contain playlists if query ambiguous)
            entries = info.get("entries", []) or []
            urls = []
            for e in entries:
                video_id = e.get("id") or e.get("url")
                if not video_id:
                    continue
                # Ensure we make a full watch URL
                if video_id.startswith("http"):
                    urls.append(video_id)
                else:
                    urls.append(f"https://www.youtube.com/watch?v={video_id}")
            # dedupe while preserving order
            seen = set()
            out = []
            for u in urls:
                if u not in seen:
                    seen.add(u)
                    out.append(u)
            return out[:max_videos]
    except Exception as ex:
        # if something goes wrong, return empty list to let the app show a clear warning
        print("yt-dlp search error:", ex)
        return []

def fetch_comments_from_videos(video_urls, limit_per_video=200, overall_limit=1000, sleep_between=0.5, progress_callback=None):
    """
    For a list of video URLs, fetch comments from each (up to limit_per_video each).
    overall_limit caps total comments collected. progress_callback is optional (function(n_collected, total_expected)).
    """
    downloader = YoutubeCommentDownloader()
    collected = []
    seen = set()
    est_total = min(len(video_urls) * limit_per_video, overall_limit)
    for vid_idx, url in enumerate(video_urls):
        try:
            gen = downloader.get_comments_from_url(url)
            for i, c in enumerate(gen):
                if i >= limit_per_video:
                    break
                txt = c.get("text", "").strip()
                if not txt:
                    continue
                if txt in seen:
                    continue
                seen.add(txt)
                collected.append(txt)
                if progress_callback:
                    progress_callback(len(collected), est_total)
                if len(collected) >= overall_limit:
                    break
            time.sleep(sleep_between)
        except Exception as e:
            # log but continue
            print(f"Warning: failed to fetch comments for {url}: {e}")
        if len(collected) >= overall_limit:
            break
    return collected

# ---------------- Load model ----------------
st.sidebar.title("Model & Settings")
st.sidebar.write(f"Model directory (local): `{MODEL_DIR}`")
try:
    tokenizer, model = load_model_and_tokenizer(MODEL_DIR)
except Exception as e:
    st.sidebar.error("Failed loading model/tokenizer. See the message on the page.")
    st.error(f"Model load error: {e}")
    st.stop()

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.write(f"Inference device: **{device}**")

# ---------------- UI ----------------
st.title("🎮 Gaming Sentiment Dashboard — Upgraded")
st.markdown("**Note:** research/demo only — not a clinical tool.")
# ---------- UI (conditional inputs) ----------
col1, col2 = st.columns([2,1])

with col1:
    source = st.selectbox(
        "Select data source",
        ["YouTube (by link)", "YouTube (by game name)", "Steam", "Custom text (paste)"]
    )

    # Show only the input relevant to the chosen source
    video_url = ""
    game_query = ""
    app_id = ""
    custom_text = ""

    if source == "YouTube (by link)":
        st.markdown("**YouTube (by link)** — paste a single video link to fetch comments from that video.")
        video_url = st.text_input("YouTube video URL (share link)", value="", placeholder="https://www.youtube.com/watch?v=...")
    elif source == "YouTube (by game name)":
        st.markdown("**YouTube (by game name)** — search top videos for a game (no API key).")
        game_query = st.text_input("Game name (e.g., Valorant)", value="", placeholder="Valorant")
    elif source == "Steam":
        st.markdown("**Steam reviews** — enter the game's Steam App ID (numeric).")
        app_id = st.text_input("Steam App ID (numeric)", value="", placeholder="e.g., 1097150")
    else:  # Custom text
        st.markdown("**Custom text** — paste one post/comment per line.")
        custom_text = st.text_area("Paste text (one per line).", height=200)

    # common controls (present regardless of source)
    num_items = st.slider("Number of items to fetch (overall)", min_value=10, max_value=2000, value=200, step=10)

with col2:
    st.markdown("**Fetch options**")
    videos_to_search = st.number_input("Top videos to search (for game name)", min_value=1, max_value=20, value=10)
    comments_per_video = st.number_input("Max comments per video", min_value=10, max_value=1000, value=200)
    sleep_between = st.number_input("Delay between video fetches (s)", min_value=0.0, max_value=5.0, value=0.4, step=0.1)
    topk = st.number_input("Top-K examples per class to show", min_value=1, max_value=10, value=3)
    allow_search = st.text_input("Filter text (leave empty for no filter)", "")
    download_name = st.text_input("CSV download filename", value=f"sentiment_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    btn = st.button("Fetch & Analyze")


# ---------------- Run analysis ----------------
results_df = pd.DataFrame(columns=["text","pred","pred_label","max_prob","probs_list"])
if btn:
    items = []
    # Decide data source and gather items
    if source == "YouTube (by link)":
        if not video_url:
            st.warning("Enter a YouTube video URL.")
            st.stop()
        items = fetch_youtube_comments(video_url, limit=num_items)
        if not items:
            st.warning("No comments found for that video.")
            st.stop()
    elif source == "YouTube (by game name)":
        if not game_query:
            st.warning("Enter a game name to search YouTube.")
            st.stop()
        if not YTSEARCH_AVAILABLE:
            st.warning("youtubesearchpython not installed; install it to enable game-name search.")
            st.stop()
        with st.spinner("Searching YouTube for top videos..."):
            video_urls = search_top_youtube_videos(game_query, max_videos=int(videos_to_search))
        if not video_urls:
            st.warning("No videos found for that game query.")
            st.stop()
        st.info(f"Found {len(video_urls)} videos — fetching comments (this may take a bit)...")
        progress = st.progress(0)
        def progress_cb(collected, expected):
            progress.progress(min(100, int(collected / max(1, expected) * 100)))
        items = fetch_comments_from_videos(video_urls,
                                           limit_per_video=int(comments_per_video),
                                           overall_limit=int(num_items),
                                           sleep_between=float(sleep_between),
                                           progress_callback=progress_cb)
        if not items:
            st.warning("No comments collected from videos. Try different settings or a different game.")
            st.stop()
    elif source == "Steam":
        if not app_id:
            st.warning("Enter Steam App ID.")
            st.stop()
        items = fetch_steam_reviews(app_id, limit=num_items)
        if not items:
            st.warning("No reviews fetched from Steam.")
            st.stop()
    else:  # custom text
        lines = [l.strip() for l in (custom_text or "").splitlines() if l.strip()]
        items = lines[:num_items]
        if not items:
            st.warning("Paste some text lines for custom mode.")
            st.stop()

    # Dedupe and trim to requested overall count (just in case)
    unique_items = []
    seen = set()
    for t in items:
        if t in seen:
            continue
        seen.add(t)
        unique_items.append(t)
        if len(unique_items) >= num_items:
            break
    items = unique_items

    st.success(f"Collected {len(items)} items — running inference...")

    # Predict
    with st.spinner("Running model inference..."):
        preds, probs = batch_predict(items, tokenizer, model, batch_size=32, device=device)
    max_probs = np.max(probs, axis=1)
    pred_labels = [LABEL_NAMES[int(p)] for p in preds]
    results_df = pd.DataFrame({
        "text": items,
        "pred": preds,
        "pred_label": pred_labels,
        "max_prob": max_probs,
        "probs_list": list(probs)
    })

    # Filter by search term if provided
    if allow_search:
        results_df = results_df[results_df["text"].str.contains(allow_search, case=False, na=False)].reset_index(drop=True)
        if results_df.empty:
            st.warning("No results after applying the text filter.")
            st.stop()

    # Counts per class
    counts = [int((results_df['pred'] == i).sum()) for i in range(5)]

    # Charts and stats
    c1, c2 = st.columns([2,1])
    with c1:
        st.subheader("Sentiment distribution (bar & pie)")
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(x=LABEL_NAMES, y=counts, marker_color=LABEL_COLORS, text=counts, textposition="auto"))
        fig_bar.update_layout(height=350, margin=dict(t=30,l=10,r=10,b=10))
        st.plotly_chart(fig_bar, use_container_width=True)

        fig_pie = go.Figure(data=[go.Pie(labels=LABEL_NAMES, values=counts, marker=dict(colors=LABEL_COLORS), hole=0.35)])
        fig_pie.update_layout(height=350, margin=dict(t=30,l=10,r=10,b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.subheader("Aggregate sentiment score")
        score = compute_weighted_score(counts)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "darkcyan"},
                   'steps': [
                       {'range': [0, 33], 'color': "#d73027"},
                       {'range': [33, 66], 'color': "#fdae61"},
                       {'range': [66, 100], 'color': "#1a9641"}
                   ]},
            number={'suffix': " (0-100)"}
        ))
        fig_gauge.update_layout(height=350)
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("**Counts**")
        for i, lab in enumerate(LABEL_NAMES):
            st.markdown(f"<span style='color:{LABEL_COLORS[i]}'>{lab}:</span> {counts[i]}", unsafe_allow_html=True)

    # Word clouds
    st.subheader("Word clouds — Positive vs Negative")
    pos_texts = results_df[results_df['pred'].isin([3,4])]['text'].tolist()
    neg_texts = results_df[results_df['pred'].isin([0,1])]['text'].tolist()
    wc_pos = make_wordcloud(pos_texts, max_words=150)
    wc_neg = make_wordcloud(neg_texts, max_words=150)
    wc_col1, wc_col2 = st.columns(2)
    with wc_col1:
        st.markdown("**Positive word cloud**")
        if wc_pos:
            fig = plt.figure(figsize=(6,3))
            plt.imshow(wc_pos, interpolation='bilinear')
            plt.axis("off")
            st.pyplot(fig)
        else:
            st.write("No positive text")
    with wc_col2:
        st.markdown("**Negative word cloud**")
        if wc_neg:
            fig = plt.figure(figsize=(6,3))
            plt.imshow(wc_neg, interpolation='bilinear')
            plt.axis("off")
            st.pyplot(fig)
        else:
            st.write("No negative text")

    # Top-k examples per class with confidence
    st.subheader("Top confident examples per class")
    for cls_idx, cls_name in enumerate(LABEL_NAMES):
        cls_df = results_df[results_df['pred'] == cls_idx].copy()
        if cls_df.empty:
            continue
        cls_df = cls_df.sort_values("max_prob", ascending=False).head(topk)
        st.markdown(f"**{cls_name} ({len(cls_df)} found)**")
        for _, row in cls_df.iterrows():
            st.markdown(f"- ({row['max_prob']:.3f}) {row['text'][:400]}")

    # Download results CSV
    csv_bytes = results_df.drop(columns=["probs_list"]).to_csv(index=False).encode("utf-8")
    st.download_button("Download results as CSV", data=csv_bytes, file_name=download_name, mime="text/csv")

    # Show dataframe
    st.subheader("All predictions (first 500 rows)")
    st.dataframe(results_df[['text','pred_label','max_prob']].head(500))

    # Save a local copy (optional)
    outfn = os.path.join(os.path.abspath(os.path.join(BASE_DIR,"..")), download_name)
    try:
        results_df.to_csv(outfn, index=False)
        st.info(f"Saved a copy to: {outfn}")
    except Exception:
        pass

# ---------------- Footer ----------------
st.markdown("---")
st.markdown("Made for demo / resume. Keep model files locally. Not a clinical tool.")
