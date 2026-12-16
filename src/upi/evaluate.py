"""Evaluation of the sentiment model and the complaint classifiers."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .data import ROOT, newest_sample
from .models import ComplaintClassifier, EmbeddingComplaintClassifier, SentimentModel, embed
from .taxonomy import CATEGORY_NAMES, label_matrix

GOLD_FILE = ROOT / "data" / "labels" / "gold_300.csv"
TEST_FROM = "2026-12-01"  # sentiment: train on everything before, test on December 2026


def load_gold():
    g = pd.read_csv(GOLD_FILE)
    g["labels"] = g["labels"].fillna("")
    return g


def gold_matrix(gold):
    return np.array([[c in lab.split(";") for c in CATEGORY_NAMES] for lab in gold["labels"]], dtype=int)


# ---------------------------------------------------------------- sentiment
def _vader(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    return np.array([sia.polarity_scores(t)["compound"] for t in texts])


def sentiment_split(df):
    d = newest_sample(df)
    d = d[(d["score"] != 3) & d["lang"].isin(["english", "hinglish", "devanagari"])].copy()
    d["is_negative"] = (d["score"] <= 2).astype(int)
    train = d[d["at"] < TEST_FROM]
    test = d[d["at"] >= TEST_FROM]
    return train, test


def evaluate_sentiment(df, embed_train_n=25000, seed=0):
    """Negative-vs-positive on December 2026 reviews, by language.

    Star rating is the label, which is noisy (people tap 1 star and write 'very good'),
    so no model can reach 100% here.
    """
    train, test = sentiment_split(df)
    preds = {}

    preds["VADER (English lexicon)"] = (_vader(test["content"]) < 0.05).astype(int)

    tfidf = SentimentModel().fit(train["content"].tolist(), train["is_negative"].values)
    preds["TF-IDF + LogReg"] = (tfidf.predict_proba(test["content"].tolist()) >= 0.5).astype(int)

    sub = train.sample(min(embed_train_n, len(train)), random_state=seed)
    E_tr = embed(sub["content"].tolist())
    E_te = embed(test["content"].tolist())
    lr = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(E_tr, sub["is_negative"])
    preds["Embeddings + LogReg"] = lr.predict(E_te)

    rows = []
    for name, p in preds.items():
        for lang, mask in [("all", np.ones(len(test), bool))] + [
                (lg, (test["lang"] == lg).values) for lg in ["english", "hinglish", "devanagari"]]:
            y = test["is_negative"].values[mask]
            rows.append({"model": name, "language": lang, "n": int(mask.sum()),
                         "accuracy": accuracy_score(y, p[mask]),
                         "negative_F1": f1_score(y, p[mask]),
                         "negative_precision": precision_score(y, p[mask], zero_division=0),
                         "negative_recall": recall_score(y, p[mask])})
    return pd.DataFrame(rows).set_index(["model", "language"]).round(3)


# ---------------------------------------------------------------- complaint classifier
def _scores(Y, P):
    out = {"micro_precision": precision_score(Y, P, average="micro", zero_division=0),
           "micro_recall": recall_score(Y, P, average="micro", zero_division=0),
           "micro_F1": f1_score(Y, P, average="micro", zero_division=0),
           "macro_F1": f1_score(Y, P, average="macro", zero_division=0)}
    out.update({f"F1_{c}": f for c, f in zip(CATEGORY_NAMES, f1_score(Y, P, average=None, zero_division=0))})
    return out


def evaluate_classifiers(train_texts, train_emb, gold, gold_emb):
    """Every option scored on the 300 hand-labelled gold reviews (never used for training)."""
    Y = gold_matrix(gold)
    texts = gold["content"].tolist()
    results = {"Keyword rules": label_matrix(texts)}

    tfidf = ComplaintClassifier().fit(train_texts)
    results["TF-IDF + LogReg"] = tfidf.predict(texts, use_rules=False)
    results["TF-IDF + LogReg, OR rules"] = tfidf.predict(texts, use_rules=True)

    emb = EmbeddingComplaintClassifier().fit(train_emb, train_texts)
    results["Embeddings + LogReg"] = emb.predict(gold_emb, texts, use_rules=False)
    results["Embeddings + LogReg, OR rules"] = emb.predict(gold_emb, texts, use_rules=True)

    table = pd.DataFrame({k: _scores(Y, P) for k, P in results.items()}).T.round(3)
    return table, emb
