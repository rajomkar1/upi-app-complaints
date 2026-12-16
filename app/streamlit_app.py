"""Complaint explorer for PhonePe, Google Pay, Paytm and BHIM reviews.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from upi.plots import APP_COLORS, CATEGORY_LABELS  # noqa: E402
from upi.taxonomy import CATEGORY_NAMES, rule_labels  # noqa: E402

st.set_page_config(page_title="UPI app complaints", layout="wide")


@st.cache_data
def load():
    cl = pd.read_csv(ROOT / "reports/complaints_labelled.csv.gz", parse_dates=["at"])
    cl["content"] = cl["content"].fillna("")
    return cl


@st.cache_resource
def load_model():
    """The embedding model is ~90 MB; if it can't be loaded the app falls back to the rules."""
    try:
        import joblib

        from upi.models import embed
        clf = joblib.load(ROOT / "models/complaint_clf.joblib")
        embed(["warm up"])
        return clf, embed
    except Exception:
        return None, None


cl = load()
st.title("What do people complain about in UPI apps?")
st.caption(f"{len(cl):,} one- and two-star Play Store reviews, {cl['at'].min():%b %Y} to {cl['at'].max():%b %Y}, "
           "sorted into categories by a classifier (embeddings + keyword rules).")

apps = st.multiselect("Apps", list(APP_COLORS), default=list(APP_COLORS))
months = st.slider("Look at the last ... months", 1, 24, 6)
d = cl[cl["app"].isin(apps) & (cl["at"] >= cl["at"].max() - pd.DateOffset(months=months))]

# ---- category share per app
share = d.groupby("app")[CATEGORY_NAMES].mean().T.reset_index(names="category")
share["category"] = share["category"].map(CATEGORY_LABELS)
long = share.melt(id_vars="category", var_name="app", value_name="share")
fig = px.bar(long, x="share", y="category", color="app", barmode="group", orientation="h",
             color_discrete_map=APP_COLORS, height=460)
fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None, xaxis_title="share of complaints",
                  legend_title=None, margin=dict(l=10, r=10, t=10, b=10))
st.subheader("Complaint categories")
st.plotly_chart(fig, width="stretch")

# ---- trend
st.subheader("Trend")
cat = st.selectbox("Category", CATEGORY_NAMES, format_func=CATEGORY_LABELS.get)
t = cl[cl["app"].isin(apps)].copy()
t["month"] = t["at"].dt.to_period("M").dt.start_time
g = t.groupby(["app", "month"]).agg(share=(cat, "mean"), n=(cat, "size")).reset_index()
g = g[g["n"] >= 300]
fig2 = px.line(g, x="month", y="share", color="app", color_discrete_map=APP_COLORS, height=340,
               hover_data={"n": True})
fig2.update_layout(yaxis_tickformat=".0%", yaxis_title=f"share: {CATEGORY_LABELS[cat]}", xaxis_title=None,
                   legend_title=None, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig2, width="stretch")
st.caption("Months with fewer than 300 complaints are hidden.")

# ---- examples
st.subheader("Read the complaints")
q = st.text_input("Search text (optional)", "")
ex = d[d[cat] == 1]
if q:
    ex = ex[ex["content"].str.contains(q, case=False, regex=False)]
ex = ex.sort_values("thumbsUpCount", ascending=False)
st.dataframe(ex[["app", "at", "score", "thumbsUpCount", "content"]].head(200), width="stretch", hide_index=True)

# ---- try it
st.subheader("Classify a review")
text = st.text_area("Type or paste a review (English or Hinglish)", "paisa kat gaya lekin receiver ko nahi mila, "
                    "customer care koi jawab nahi de raha")
if text.strip():
    clf, embed = load_model()
    if clf is not None:
        pred = clf.predict(embed([text]), [text])[0]
        labels = [CATEGORY_LABELS[c] for c, v in zip(CATEGORY_NAMES, pred) if v]
        source = "classifier"
    else:
        labels = [CATEGORY_LABELS[c] for c in CATEGORY_NAMES if c in rule_labels(text)]
        source = "keyword rules (model not available)"
    st.write(", ".join(f"**{x}**" for x in labels) if labels else "No specific complaint category found.")
    st.caption(f"by {source}")
