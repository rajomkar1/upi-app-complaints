"""Text models: sentiment and complaint-type classification.

Both use the same TF-IDF recipe: word 1-2 grams plus character 2-5 grams. The character
part is what makes it work on Hinglish, where the same word gets spelled five ways
(nahi / nhi / nahin / nai / nahii) and a word-level model sees five unrelated tokens.
"""
import warnings

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from .taxonomy import CATEGORY_NAMES, label_matrix

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# scikit-learn 1.10 renamed C to alpha; C still works and keeps older versions happy
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


class TextVectorizer:
    def __init__(self, max_word=40000, max_char=60000):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_word,
                                    sublinear_tf=True, lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5,
                                    max_features=max_char, sublinear_tf=True, lowercase=True)

    def fit(self, texts):
        self.word.fit(texts)
        self.char.fit(texts)
        return self

    def transform(self, texts):
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()


class SentimentModel:
    """Negative (1-2 stars) vs positive (4-5 stars), trained on the star ratings."""

    def __init__(self, C=4.0):
        self.vec = TextVectorizer()
        self.clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")

    def fit(self, texts, is_negative):
        X = self.vec.fit(texts).transform(texts)
        self.clf.fit(X, is_negative)
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))[:, 1]


class ComplaintClassifier:
    """Multi-label complaint type, trained on the keyword rules' labels (weak supervision).

    A review is positive for a category if the rules fire for it, negative otherwise. The
    model then generalises from the words around the keywords, which is how it finds
    complaints the rules miss ("app nahi khul raha", "money stuck since 3 days").
    """

    def __init__(self, C=4.0, threshold=0.5):
        self.vec = TextVectorizer()
        self.clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000), n_jobs=1)
        self.threshold = threshold

    def fit(self, texts, Y=None):
        Y = label_matrix(texts) if Y is None else Y
        X = self.vec.fit(texts).transform(texts)
        self.clf.fit(X, Y)
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))

    def predict(self, texts, use_rules=True):
        """Model prediction, optionally OR-ed with the rules (rules are very precise)."""
        P = (self.predict_proba(texts) >= self.threshold).astype(int)
        if use_rules:
            P = np.maximum(P, label_matrix(texts))
        return P

    def labels(self, texts, use_rules=True):
        P = self.predict(texts, use_rules)
        return [[c for c, v in zip(CATEGORY_NAMES, row) if v] for row in P]


_ENCODER = None


def embed(texts, batch_size=128):
    """Sentence embeddings (384-d). The model is loaded once and reused."""
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer
        _ENCODER = SentenceTransformer(EMBED_MODEL)
    return _ENCODER.encode(list(texts), batch_size=batch_size, show_progress_bar=False,
                           normalize_embeddings=True)


class EmbeddingComplaintClassifier:
    """Same weak-supervision idea, but on sentence embeddings instead of TF-IDF.

    This was the best option on the hand-labelled gold set (notebook 05): embeddings
    generalise by meaning, so a review that never says "refund" but says "money not
    returned to my account" still lands near the refund reviews.
    """

    def __init__(self, C=1.0, threshold=0.5):
        self.clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000), n_jobs=1)
        self.threshold = threshold

    def fit(self, embeddings, texts):
        self.clf.fit(embeddings, label_matrix(texts))
        return self

    def predict_proba(self, embeddings):
        return self.clf.predict_proba(embeddings)

    def predict(self, embeddings, texts, use_rules=True):
        P = (self.predict_proba(embeddings) >= self.threshold).astype(int)
        if use_rules:
            P = np.maximum(P, label_matrix(texts))
        return P
