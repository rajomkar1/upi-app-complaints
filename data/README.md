# Data

## raw/
Google Play Store reviews (country: India, interface language: English) collected on 15-16 Dec 2026 with
`scripts/scrape_reviews.py`, which uses the open-source `google-play-scraper` package.

| file | what |
|---|---|
| `reviews_<app>.csv.gz` | the 40,000 newest reviews, all star ratings |
| `reviews_<app>_1star.csv.gz` | up to 30,000 newest 1-star reviews (goes further back in time) |
| `reviews_<app>_2star.csv.gz` | up to 10,000 newest 2-star reviews |

Apps: PhonePe (`com.phonepe.app`), Google Pay (`com.google.android.apps.nbu.paisa.user`),
Paytm (`net.one97.paytm`), BHIM (`in.org.npci.upiapp`).

Columns: `reviewId, content, score, thumbsUpCount, reviewCreatedVersion, at, repliedAt, replied`.

**Privacy:** reviewer names and profile pictures were never stored. Phone numbers, UPI IDs, e-mail addresses and long
numbers (transaction / account numbers) inside the review text are replaced with `<phone>`, `<upi_id>`, `<email>`,
`<long_number>`. Reviews are public on the Play Store; they are shared here only for non-commercial analysis.
If you are a reviewer and want a review removed, open an issue with its `reviewId`.

## processed/
`reviews_clean.csv.gz`: all files combined, de-duplicated (294,201 reviews), with language tag, word count and month.
Built by `scripts/build_dataset.py`.

## labels/
`gold_300.csv`: 300 one- and two-star reviews (75 per app, random, at least 3 words), each read and labelled with its
complaint categories (`labels`, `;`-separated, empty = no specific complaint). Used only to *evaluate* the classifiers.
