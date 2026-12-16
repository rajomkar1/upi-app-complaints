"""Train the sentiment model and the complaint classifier, label every complaint.

    python scripts/train_models.py        # ~20 min on a laptop CPU (embeddings)

Outputs
    reports/sentiment_eval.csv           sentiment scores by language
    reports/classifier_eval.csv          gold-set scores of every complaint model
    reports/complaints_labelled.csv.gz   every 1-2 star review with its predicted categories
    models/complaint_clf.joblib          the final classifier (embeddings + LR)
"""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from upi.data import load_reviews  # noqa: E402
from upi.evaluate import evaluate_classifiers, evaluate_sentiment, gold_matrix, load_gold  # noqa: E402
from upi.models import embed  # noqa: E402
from upi.taxonomy import CATEGORY_NAMES  # noqa: E402

REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

if __name__ == "__main__":
    df = load_reviews()
    gold = load_gold()

    print("sentiment ...")
    sent = evaluate_sentiment(df)
    sent.to_csv(REPORTS / "sentiment_eval.csv")
    print(sent)

    print("complaint classifiers ...")
    complaints = df[(df["score"] <= 2) & (df["n_words"] >= 3)].copy()
    train = complaints[~complaints["reviewId"].isin(gold["reviewId"])]
    print(f"  embedding {len(complaints):,} complaints")
    E_all = embed(complaints["content"].tolist())
    is_train = ~complaints["reviewId"].isin(gold["reviewId"]).values
    E_gold = embed(gold["content"].tolist())

    scores, final = evaluate_classifiers(train["content"].tolist(), E_all[is_train],
                                         gold, E_gold)
    scores.to_csv(REPORTS / "classifier_eval.csv")
    print(scores)

    P = final.predict(E_all, complaints["content"].tolist())
    out = complaints[["reviewId", "app", "score", "at", "month", "week", "lang", "thumbsUpCount",
                      "replied", "reviewCreatedVersion", "source", "content"]].copy()
    for j, c in enumerate(CATEGORY_NAMES):
        out[c] = P[:, j]
    out["n_categories"] = P.sum(axis=1)
    out.to_csv(REPORTS / "complaints_labelled.csv.gz", index=False)
    print(f"labelled {len(out):,} complaints")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(final, MODELS / "complaint_clf.joblib")
    print("gold set predictions saved too")
    g = gold.copy()
    g["predicted"] = [";".join(c for c, v in zip(CATEGORY_NAMES, row) if v)
                      for row in final.predict(E_gold, gold["content"].tolist())]
    g["true"] = [";".join(c for c, v in zip(CATEGORY_NAMES, row) if v) for row in gold_matrix(gold)]
    g.to_csv(REPORTS / "gold_predictions.csv", index=False)
    np.random.seed(0)
