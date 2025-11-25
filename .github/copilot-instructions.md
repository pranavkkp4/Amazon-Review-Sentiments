<!-- Copilot / AI agent guidance for the Amazon Review Sentiment repo -->
# Copilot instructions — Amazon Review Sentiment

Purpose
- Provide focused, actionable guidance for AI coding agents working in this repo.

Big picture
- This is a small applied-NLP pipeline: text CSV -> TF–IDF features -> baseline classifiers.
- Preprocessing and feature persistence live in `src/preprocess.py`; training and eval live in `src/train_models.py`.
- Persisted artifacts are stored under `data/` (features, labels, vectorizer).

Key files
- `src/preprocess.py`: loads `data/amazon_reviews_sample.csv`, cleans text and builds a `TfidfVectorizer`.
- `src/train_models.py`: loads the saved features and labels, splits, and evaluates three scikit-learn baselines.
- `src/utils.py`: small helper for resolving the project root.
- `data/amazon_reviews_sample.csv`: canonical column names the code expects: `review_text`, `sentiment_label`, `star_rating`.
- `index.html` and `assets/`: GitHub Pages landing; avoid changing unless updating documentation/site.

Data and persistence conventions
- Preprocessing saves three artifacts (paths defined in `src/preprocess.py`):
  - features: `data/features_sentiment.npz` (joblib dump of TF–IDF matrix)
  - labels: `data/labels_sentiment.csv` (CSV with `sentiment_label` column)
  - vectorizer: `data/tfidf_vectorizer.joblib` (joblib dump)
- Always preserve column names when replacing the dataset.

Patterns & code conventions
- Use `Path(__file__).resolve().parents[1]` (see `ROOT` in scripts) to compute repo root.
- Persist with `joblib.dump` and read with `joblib.load` (consistent across scripts).
- TF–IDF config is built in `build_tfidf()`; common knobs to change: `max_features`, `ngram_range`.
- Models in `train_models.py` are standard scikit-learn estimators (LogisticRegression, LinearSVC, RandomForest).

Developer workflows (commands)
- Create venv and install deps (PowerShell):
  `python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt` (if you add one)
- Quick run (PowerShell):
  `python src/preprocess.py`  # builds and saves features
  `python src/train_models.py`  # trains and prints metrics
- If you modify feature schema, re-run `src/preprocess.py` before training.

When making changes
- If changing preprocessing (tokenization, TF–IDF params) update `src/preprocess.py` and persist new artifacts.
- If adding a new model, add it to the `models` list in `src/train_models.py` and keep evaluation prints consistent.
- For larger experiments, keep new artifacts in `data/` with clear filenames and update code that loads them.

Example tasks AI agents can do (explicit)
- Tune TF–IDF: edit `build_tfidf()` in `src/preprocess.py` (change `max_features` or `ngram_range`) and re-run preprocessing.
- Add a new evaluation metric: modify `evaluate_model()` in `src/train_models.py` to compute and print ROC-AUC or classification reports.
- Convert saved features to disk-friendly formats: if converting `features_sentiment.npz` to sparse `.npz`, keep tests that `joblib.load` still works.

What not to assume
- There is no `requirements.txt` by default; follow `README.md` for dependency hints (numpy, pandas, scikit-learn, matplotlib, joblib).
- The sample dataset is small and synthetic—do not assume production-scale data shapes.

If unclear or incomplete
- Ask which environment the user wants (Windows PowerShell vs. Unix) and whether to add a `requirements.txt`.
- Request permission before changing `index.html` (GitHub Pages content).

Feedback
- If any section is unclear or you want more examples (unit tests, CI, or experiment tracking), say which and I will iterate.
