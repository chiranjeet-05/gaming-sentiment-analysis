# streamlit_demo_eval.py
# Streamlit app to demo evaluation using labeled_flexible_demo.csv (or upload your own)
# Run: streamlit run streamlit_demo_eval.py

import streamlit as st
import pandas as pd
import numpy as np
import io
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Demo: Sentiment Evaluation", layout="wide")
st.title("Demo — Sentiment Evaluation (flexible labeled CSV)")

DEFAULT_PATH = "labeled_flexible_demo.csv"

LABEL_NAMES = ["Strongly Negative", "Negative", "Neutral", "Positive", "Strongly Positive"]
label_to_num = {name: i for i, name in enumerate(LABEL_NAMES)}

col1, col2 = st.columns([2,1])
with col1:
    st.markdown("**Load dataset** — use the demo CSV or upload your own (must include `text`, `pred`, `pred_label`, `max_prob` or similar).")
    uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"])
    use_demo = st.checkbox("Use demo labeled CSV (created automatically)", value=True)

with col2:
    st.markdown("**Display options**")
    min_conf = st.slider("Confidence threshold to treat as 'auto-labeled' (only used if you want to recompute `true_label`)", 0.0, 1.0, 0.8, 0.05)
    include_unknown = st.checkbox("Include 'Unknown' rows in metrics (not recommended)", value=False)

# Load dataframe
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.success(f"Loaded uploaded CSV — {len(df)} rows")
    except Exception as e:
        st.error("Failed to read uploaded CSV: " + str(e))
        st.stop()
else:
    p = Path(DEFAULT_PATH)
    if use_demo and p.exists():
        df = pd.read_csv(p)
        st.success(f"Loaded demo CSV from {DEFAULT_PATH} — {len(df)} rows")
    else:
        st.warning("Demo CSV not found and no file uploaded. Please upload a CSV or ensure demo file is at /mnt/data/labeled_flexible_demo.csv")
        st.stop()

# Basic preview
st.subheader("Preview")
st.dataframe(df.head(8))

# Normalize column names
text_col = None
for c in ["text","comment","content","body"]:
    if c in df.columns:
        text_col = c
        break
if text_col is None:
    text_col = st.selectbox("Select text column", options=list(df.columns), index=0)

pred_col = None
for c in ["pred","prediction","pred_num"]:
    if c in df.columns:
        pred_col = c
        break
if pred_col is None:
    pred_col = st.selectbox("Select prediction (numeric) column", options=[None]+list(df.columns), index=0)

pred_label_col = None
for c in ["pred_label","predicted_label","sentiment"]:
    if c in df.columns:
        pred_label_col = c
        break
if pred_label_col is None:
    pred_label_col = st.selectbox("Select prediction label column", options=[None]+list(df.columns), index=0)

conf_col = None
for c in ["max_prob","pred_conf","confidence","score","prob"]:
    if c in df.columns:
        conf_col = c
        break

# If demo file uses 'true_label' column we keep it; else create using threshold
if "true_label" in df.columns:
    pass
else:
    if conf_col is None:
        st.warning("No confidence column found in CSV; cannot auto-generate 'true_label' from threshold.")
        df["true_label"] = "Unknown"
    else:
        df["true_label"] = df.apply(lambda r: r[pred_label_col] if float(r[conf_col]) >= float(min_conf) else "Unknown", axis=1)

if st.button("Recompute true_label using current threshold"):
    if conf_col is None or pred_label_col is None:
        st.warning("Need both a confidence column and pred_label column to recompute.")
    else:
        df["true_label"] = df.apply(lambda r: r[pred_label_col] if float(r[conf_col]) >= float(min_conf) else "Unknown", axis=1)
        st.success(f"Recomputed true_label using threshold {min_conf:.2f}")

# Map text labels to numeric
def map_label_to_num(x):
    if pd.isna(x): return None
    s = str(x).strip()
    if s.isdigit(): return int(s)
    s_low = s.lower()
    for i, name in enumerate(LABEL_NAMES):
        if name.lower() == s_low:
            return i
    if "neg" in s_low and "strong" in s_low: return 0
    if "neg" in s_low: return 1
    if "neu" in s_low: return 2
    if "pos" in s_low and "strong" not in s_low: return 3
    if "pos" in s_low and "strong" in s_low: return 4
    return None

df["pred_num"] = df[pred_col].apply(lambda x: int(x) if pd.notna(x) else map_label_to_num(x)) if pred_col in df.columns else df[pred_label_col].apply(map_label_to_num)
df["true_num"] = df["true_label"].apply(map_label_to_num)

# Filter unknowns
if not include_unknown:
    eval_df = df[df["true_label"] != "Unknown"].copy()
else:
    eval_df = df.copy()

st.write(f"Evaluable rows (true_label != Unknown): {len(eval_df)} / {len(df)}")

# ✅ ROBUST METRICS BLOCK (handles missing classes)
if eval_df["true_label"].notna().any() and len(eval_df) > 0:
    y_true = eval_df["true_num"].astype(int).values
    y_pred = eval_df["pred_num"].astype(int).values

    present_labels = sorted(list(set(np.unique(y_true)).union(set(np.unique(y_pred)))))
    present_target_names = [LABEL_NAMES[i] if 0 <= i < len(LABEL_NAMES) else str(i) for i in present_labels]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    st.subheader("Metrics")
    st.metric("Accuracy", f"{acc*100:.2f}%")
    st.metric("Macro F1", f"{macro_f1:.4f}")

    st.subheader("Classification report (only present classes)")
    report_text = classification_report(y_true, y_pred, labels=present_labels, target_names=present_target_names, digits=4)
    st.text(report_text)

    st.subheader("Confusion matrix")
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    fig, ax = plt.subplots(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=present_target_names, yticklabels=present_target_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — Acc {acc*100:.2f}%")
    st.pyplot(fig)
else:
    st.warning("No ground-truth labels available — cannot compute accuracy or confusion matrix.")

# ---------- Remaining visualizations ----------
st.subheader("Predicted class distribution")
try:
    pred_names = df["pred_label"].astype(str)
    dist = pred_names.value_counts().reindex(LABEL_NAMES).fillna(0)
except Exception:
    dist = df["pred_num"].map(lambda x: LABEL_NAMES[int(x)] if pd.notna(x) else "Unknown").value_counts().reindex(LABEL_NAMES).fillna(0)
fig2, ax2 = plt.subplots(figsize=(7,4))
dist.plot(kind="bar", ax=ax2)
ax2.set_ylabel("Count")
st.pyplot(fig2)

fig3, ax3 = plt.subplots(figsize=(5,5))
dist.plot(kind="pie", autopct="%1.1f%%", ax=ax3)
ax3.set_ylabel("")
st.pyplot(fig3)

if conf_col in df.columns:
    st.subheader("Prediction confidence histogram")
    fig4, ax4 = plt.subplots(figsize=(6,3))
    df[conf_col].dropna().astype(float).plot(kind="hist", bins=30, ax=ax4)
    st.pyplot(fig4)

st.subheader("Top high-confidence examples per predicted label")
for lab in LABEL_NAMES:
    sub = df[df["pred_label"] == lab].sort_values(by=(conf_col if conf_col in df.columns else None), ascending=False).head(3)
    if len(sub) > 0:
        st.markdown(f"**{lab}**")
        for i, row in sub.iterrows():
            st.write(f"- {row[text_col][:280]}  _(pred_conf={row[conf_col] if conf_col in df.columns else 'N/A'})_")

out_df = df.copy()
out_df["correct"] = None
if "true_num" in out_df.columns:
    mask = out_df["true_num"].notna()
    out_df.loc[mask, "correct"] = (out_df.loc[mask, "true_num"].astype(int) == out_df.loc[mask, "pred_num"].astype(int))

csv_bytes = out_df.to_csv(index=False).encode("utf-8")
st.download_button("Download evaluation CSV", data=csv_bytes, file_name="evaluation_output.csv", mime="text/csv")
