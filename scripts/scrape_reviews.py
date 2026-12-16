"""Collect Play Store reviews (India, English interface) for the four big UPI apps.

    python scripts/scrape_reviews.py --per-app 40000              # newest reviews, all ratings
    python scripts/scrape_reviews.py --per-app 30000 --score 1    # only 1-star, goes further back
    python scripts/scrape_reviews.py --per-app 10000 --score 2

Reviews come newest-first. User names and profile pictures are dropped on the spot:
the analysis doesn't need them and they shouldn't end up in a public repo.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, reviews

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

APPS = {
    "PhonePe": "com.phonepe.app",
    "Google Pay": "com.google.android.apps.nbu.paisa.user",
    "Paytm": "net.one97.paytm",
    "BHIM": "in.org.npci.upiapp",
}
KEEP = ["reviewId", "content", "score", "thumbsUpCount", "reviewCreatedVersion", "at", "repliedAt"]


def scrape(app_id, n, score=None, batch=200, pause=0.5):
    rows, token = [], None
    while len(rows) < n:
        for attempt in range(4):
            try:
                result, token = reviews(app_id, lang="en", country="in", sort=Sort.NEWEST,
                                        count=batch, filter_score_with=score,
                                        continuation_token=token)
                break
            except Exception as e:  # network hiccups / throttling
                print("  retry", attempt + 1, type(e).__name__)
                time.sleep(5 * (attempt + 1))
        else:
            break
        if not result:
            break
        rows.extend(result)
        if len(rows) % 5000 < batch:
            print(f"  {len(rows):>6} reviews, oldest so far {result[-1]['at']:%Y-%m-%d}")
        if token is None or token.token is None:
            break
        time.sleep(pause)
    df = pd.DataFrame(rows)
    df["replied"] = df["replyContent"].notna()
    return df[KEEP + ["replied"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-app", type=int, default=40000)
    ap.add_argument("--score", type=int, choices=[1, 2, 3, 4, 5], default=None,
                    help="only reviews with this star rating")
    args = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, app_id in APPS.items():
        print(name)
        df = scrape(app_id, args.per_app, score=args.score)
        df.insert(0, "app", name)
        suffix = f"_{args.score}star" if args.score else ""
        out = RAW_DIR / f"reviews_{name.lower().replace(' ', '_')}{suffix}.csv.gz"
        df.to_csv(out, index=False)
        print(f"  saved {len(df)} -> {out.name}  ({df['at'].min():%Y-%m-%d} to {df['at'].max():%Y-%m-%d})")
