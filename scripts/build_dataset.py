"""Raw scraped files -> one clean, de-duplicated, PII-masked table.

    python scripts/build_dataset.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from upi.data import PROCESSED_FILE, clean, load_raw, mask_pii  # noqa: E402

if __name__ == "__main__":
    raw = load_raw()
    print(f"raw reviews (after de-duplication): {len(raw):,}")
    df = clean(raw)
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_FILE, index=False)
    print(f"saved {len(df):,} rows -> {PROCESSED_FILE.relative_to(ROOT)}")
    print(df.groupby(["app", "source"]).size().unstack())

    # the raw files go public too, so mask them in place as well
    import pandas as pd
    for f in sorted((ROOT / "data" / "raw").glob("reviews_*.csv.gz")):
        d = pd.read_csv(f)
        d["content"] = d["content"].map(mask_pii)
        d.to_csv(f, index=False)
    print("raw files masked")
