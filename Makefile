.PHONY: install test lint scrape data train app all

install:
	pip install -r requirements.txt
	pip install -e .

test:
	python -m pytest -q

lint:
	ruff check src scripts tests app

scrape:
	python scripts/scrape_reviews.py --per-app 40000
	python scripts/scrape_reviews.py --per-app 30000 --score 1
	python scripts/scrape_reviews.py --per-app 10000 --score 2

data:
	python scripts/build_dataset.py

train:
	python scripts/train_models.py

app:
	streamlit run app/streamlit_app.py

all: data train test
