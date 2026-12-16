# What do people complain about in UPI apps?

[![tests](https://github.com/rajomkar1/upi-app-complaints/actions/workflows/tests.yml/badge.svg)](https://github.com/rajomkar1/upi-app-complaints/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

I collected 294,000 Play Store reviews of **PhonePe, Google Pay, Paytm and BHIM** and built an NLP pipeline that
handles English, Hinglish and Hindi. It sorts complaints into categories automatically and tracks how they change
over time for each app.

UPI handles most of India's digital payments, and everyone has a story about a payment that "got stuck". I wanted
to know what actually makes people angry at these apps, whether the four apps fail in different ways, and whether a
model can read complaints written the way Indians actually write them: *"paisa kat gaya lekin receiver ko nahi mila"*.

![heatmap](reports/figures/06_app_category_heatmap.png)

## Key findings

- **Each app fails differently.** BHIM's complaints are about login/onboarding (37%) and bugs (46%). Google Pay's
  stand-out is cashback & rewards (17%). Paytm's is bugs (31%) plus support and fraud mentions. PhonePe's is **charges,
  autopay & ads (14%)**: recharge platform fees, autopay that can't be cancelled, the gold-buying upsell.
- **Failed payments are only 5-12% of complaints, in every app and every month.** The UPI rails work; people are angry
  about everything built around them.
- **Complaints track specific incidents.** Paytm's bug share jumped from ~14% to ~47% in early 2026, when 820 reviews
  reported *"Device environment is not correct"*; it was gone by October. Google Pay's bug share hit 49% in May 2026
  when the app froze after an update. BHIM had a year-long onboarding crisis: 50-65% of its complaints from Dec 2023 to
  Sep 2024 were about "unable to onboard you".
- **Promotions create complaints.** BHIM got at most 24 cashback complaints a year before 2024, then 921 in 2025 and
  1,391 in 2026, once it started advertising cashback.
- **Hinglish reviewers are almost 3× as negative** (45% of Hinglish reviews are 1-2★ vs 16% of English ones), and that
  holds inside every app. A tool that only reads English misses a big share of real complaints.
- **The off-the-shelf sentiment tool breaks on Indian text.** VADER is 90% accurate on English reviews but 46% on Hinglish
  and 23% on Hindi. A TF-IDF model with character n-grams gets 95% / 78% / 92%.
- **Star averages are easy to move.** BHIM's review volume jumped ~10× for two weeks in April 2026 with 2-word 5★ reviews,
  which looks like an in-app "rate us" prompt, so I don't compare apps by average rating.
- **Developer replies are strategic.** Paytm and BHIM reply to ~100% of complaints (templates). PhonePe answers ~90% of
  complaints about bugs and login but only 47% of those about its charges. Google Pay answers 11% of complaints about
  its customer support.

## The complaint classifier

There were no labels, so I used **weak supervision**. Keyword rules in English, Hinglish and Hindi produce noisy labels,
and a classifier trained on those labels is OR-ed with the rules. Everything is evaluated on a **gold set of 300
hand-labelled complaints** that was never used for training. The rules were frozen before labelling.

| Model (multi-label, 8 categories) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Keyword rules only | 0.87 | 0.67 | 0.76 |
| TF-IDF + LogReg (trained on rule labels) | 0.88 | 0.65 | 0.75 |
| TF-IDF + LogReg, OR rules | 0.87 | 0.69 | 0.77 |
| Sentence embeddings + LogReg | **0.91** | 0.59 | 0.71 |
| **Embeddings + LogReg, OR rules (final)** | 0.86 | **0.73** | **0.79** |

The hardest category is "payment failed / stuck" (F1 0.53): people describe it in a hundred ways, and it overlaps with
refund and fraud. With 300 test reviews, differences of ±0.02 are noise.

![f1](reports/figures/05_classifier_f1.png)

## How the project went (phases)

| Phase | What I did | Where |
|---|---|---|
| 1. Framing | What do users complain about, how do the apps differ, can it be automated for Hinglish too | this README |
| 2. Data collection | Two scraping passes per app (40k newest + 40k 1-2★ going back to 2019-2024); no user names; phone numbers, UPI IDs and e-mails masked | `scripts/scrape_reviews.py`, `01` |
| 3. Cleaning & language | De-duplication, my own Hinglish detector (langdetect tagged 0% of Hinglish as Hindi, 30% as Indonesian) | `src/upi/data.py`, `01` |
| 4. EDA | Rating mix, review length, developer reply behaviour, Hinglish negativity, BHIM's review burst | `02` |
| 5. Sentiment | VADER vs TF-IDF (char n-grams) vs sentence embeddings, scored by language on December 2026 | `03` |
| 6. Topic discovery | BERTopic on 15k complaints: 51 topics, each app's signature problem | `04` |
| 7. Complaint classifier | 8-category taxonomy, keyword rules, weak supervision, 300-review gold set, error analysis | `05`, `src/upi/taxonomy.py` |
| 8. Insights | Category share per app, monthly trends, incidents, reply rates, most-upvoted complaints | `06` |
| 9. Dashboard | Streamlit explorer with a "classify a review" box | `app/` |

## Things I learned

- **Character n-grams beat "smart" embeddings on Hinglish sentiment.** *nahi / nhi / nahin / nai* are four tokens to a
  word model but almost the same thing to a character model. The English embedding model has never seen any of them, and
  in BERTopic it even clustered all Hinglish reviews into one "topic" by language instead of meaning.
- **Good keyword rules are most of the work.** The model on top adds +3 F1 points, mostly recall.
- **Labels from star ratings are noisy.** "1★ super app" and "5★ worst" are common, so the sentiment F1 (~0.70) understates
  the model.
- **Use the unbiased sample for shares.** The 1-2★ pass is great for studying complaints and useless for "what % of reviews
  are negative". Keeping the two apart (`newest_sample()`) avoided a wrong headline.
- **The most upvoted complaints didn't fit my taxonomy.** PhonePe's gold upsell "dark pattern" (1,075 👍) and Google Pay
  masking UPI IDs (9,242 👍) are about product decisions, not breakage. That's the next category to add.

## Limitations

- Play Store reviewers are not all users: they skew towards people with a problem *and* the energy to write about it.
- The Hinglish detector is a word list (spot-checked, not formally evaluated), and Devanagari reviews are the classifier's
  weakest spot.
- The gold set is 300 reviews labelled by one person; refund has only 8 examples.
- Reviews are public, but scraping them may conflict with the Play Store's terms. The data here is for non-commercial
  analysis only, with personal details masked.

## Run it yourself

```bash
git clone https://github.com/rajomkar1/upi-app-complaints.git
cd upi-app-complaints
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python -m pytest                    # text-processing tests
python scripts/build_dataset.py     # raw -> data/processed (1 min)
python scripts/train_models.py      # sentiment eval + classifier + label all complaints (~25 min on CPU)
streamlit run app/streamlit_app.py
```

Or with `make`: `make install`, `make test`, `make data`, `make train`, `make app`. To collect fresh reviews:
`make scrape` (about 30 minutes; the numbers will differ from mine because reviews change every day).

The notebooks read the saved outputs in `reports/`, so they open without re-running anything (04 recomputes its
embeddings, ~2 min).

**Deploying the dashboard:** on [share.streamlit.io](https://share.streamlit.io) choose this repo and `app/streamlit_app.py`.
It uses the light `app/requirements.txt`; without the embedding model the "classify a review" box falls back to the
keyword rules.

```
├── .github/workflows/  CI: lint + tests on every push
├── app/                Streamlit complaint explorer
├── data/               raw reviews, cleaned table, 300-review gold set (see data/README.md)
├── models/             final complaint classifier (logistic regression on embeddings)
├── notebooks/          01-06, the analysis in order
├── reports/            labelled complaints, evaluation tables, figures
├── scripts/            scrape, build dataset, train models
├── src/upi/            data & language, taxonomy & rules, models, evaluation, plot style
├── tests/              PII masking, language tags, rules, gold-set checks
├── Makefile
└── pyproject.toml
```

## Data

Public Google Play reviews collected on 15-16 Dec 2026 with `google-play-scraper`. No reviewer names or pictures are
stored; personal details in the text are masked. Details in [data/README.md](data/README.md).
