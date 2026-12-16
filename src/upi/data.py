"""Loading, privacy masking, cleaning and language tagging of the scraped reviews."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_FILE = ROOT / "data" / "processed" / "reviews_clean.csv.gz"
APPS = ["PhonePe", "Google Pay", "Paytm", "BHIM"]

# ---------------------------------------------------------------- privacy
# People paste their phone number, UPI id or transaction id into reviews hoping for help.
# None of that should sit in a public repo.
_PATTERNS = [
    (re.compile(r"[\w.\-]{2,}@[a-zA-Z]{2,}\.[a-zA-Z.]{2,}"), "<email>"),
    (re.compile(r"\b[\w.\-]{2,}@[a-zA-Z]{2,}\b"), "<upi_id>"),          # name@ybl, 98xxxx@paytm
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"), "<phone>"),
    (re.compile(r"(?<!\d)\d{11,}(?!\d)"), "<long_number>"),          # txn / UTR / account numbers
]


def mask_pii(text):
    if not isinstance(text, str):
        return text
    for pat, repl in _PATTERNS:
        text = pat.sub(repl, text)
    return text


# ---------------------------------------------------------------- language
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
OTHER_INDIC = re.compile(r"[ঀ-෿]")  # Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam
LATIN_WORD = re.compile(r"[a-z]+")

# Very common Hindi function words / verbs as people type them in Latin script.
# Chosen so that none of them is also a common English word ("me", "to", "the" are out).
# "aap" (you) is out too: in these reviews it's mostly a misspelling of "app" ("very good aap").
HINGLISH_WORDS = set("""
hai hain nahi nahin nhi nai nahii kya kyu kyun kyon kab kaise kaisa kaha kahan
mera mere meri mujhe hum hame hamara aapka aapke apna apne yeh ye woh wo
raha rahi rahe tha thi ho hota hoti hoga hogi gaya gayi gye kar karo karna karta
kiya kiye diya diye liya lekin aur bhi sab bahut bohot bahot bhut jyada zyada
paisa paise paiso rupaye wapas vapas abhi tak koi kuch kuchh kabhi sirf bilkul
accha acha achha bekar bakwas faltu ghatiya chal chalta chalti
milta mila mili mile milega batao bata baar dikha dikhata jata jaata jati
ka ke ki ko se kr rha rhi rhe jb mtlb hn
""".split())


# words that on their own almost guarantee the review is Hindi typed in Latin letters
STRONG_HINGLISH = {"hai", "hain", "nahi", "nahin", "nhi", "raha", "rha", "kya", "kyu", "mera", "mujhe",
                   "bahut", "bohot", "paisa", "paise", "kar", "karo", "nahii"}


def language(text):
    if not isinstance(text, str) or not text.strip():
        return "empty"
    if DEVANAGARI.search(text):
        return "devanagari"
    if OTHER_INDIC.search(text):
        return "other_indic"
    words = LATIN_WORD.findall(text.lower())
    if not words:
        return "emoji_only"
    hits = sum(w in HINGLISH_WORDS for w in words)
    strong = any(w in STRONG_HINGLISH for w in words)
    # 2+ Hindi words, or one very typical one ("nice app but thoda slow hai"), or a short review
    # that is mostly Hindi ("bekar app")
    if hits >= 2 or strong or (hits == 1 and len(words) <= 3):
        return "hinglish"
    return "english"


# ---------------------------------------------------------------- loading
def load_raw():
    frames = []
    for f in sorted(RAW_DIR.glob("reviews_*.csv.gz")):
        d = pd.read_csv(f)
        d["source"] = "low_rating_pass" if "star" in f.name else "newest_pass"
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # the same review shows up in both passes; keep one copy
    df = df.drop_duplicates("reviewId", keep="first")
    df["at"] = pd.to_datetime(df["at"])
    return df


def clean(df):
    d = df.copy()
    d["content"] = d["content"].astype("string").fillna("").map(mask_pii)
    d["lang"] = d["content"].map(language)
    d["n_words"] = d["content"].str.split().str.len().fillna(0).astype(int)
    d["month"] = d["at"].dt.to_period("M").astype(str)
    d["week"] = d["at"].dt.to_period("W").dt.start_time
    d["label_sentiment"] = pd.cut(d["score"], [0, 2, 3, 5], labels=["negative", "neutral", "positive"])
    return d.reset_index(drop=True)


def load_reviews(processed=True):
    if processed and PROCESSED_FILE.exists():
        d = pd.read_csv(PROCESSED_FILE, parse_dates=["at", "week"])
        d["content"] = d["content"].fillna("")
        return d
    return clean(load_raw())


def newest_sample(df):
    """Only the all-ratings pass: the fair sample for rating mix and sentiment shares.

    The 1-2 star pass over-represents complaints on purpose, so it must not be used to say
    'X% of PhonePe reviews are negative'.
    """
    return df[df["source"] == "newest_pass"]
