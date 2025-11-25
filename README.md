
# Amazon Review Sentiment: Applied NLP Project

This repository contains an end-to-end natural language processing (NLP) project that predicts sentiment
and star ratings from product reviews. It is designed to mirror the workflow of an applied scientist
working with large-scale e-commerce text data.

The repository is both **GitHub Pages ready** (via `index.html`) and **experiment ready**
(via Python scripts in `src/`).

## Project Goals

- Turn raw text reviews into structured features using TF–IDF.
- Frame two tasks:
  - Sentiment classification (positive / negative / neutral).
  - Star rating prediction (1–5 stars as classes).
- Train and compare multiple baseline models on the same features.
- Evaluate with clear metrics and provide a clean, reproducible structure.

## Repository Structure

```text
amazon-review-sentiment-ml/
├── index.html              # Landing page for GitHub Pages
├── README.md               # This file
├── assets/
│   ├── style.css           # Styling for the landing page
│   └── sentiment_distribution.png
├── data/
│   └── amazon_reviews_sample.csv   # Tiny toy dataset
└── src/
    ├── preprocess.py       # Text cleaning and TF–IDF vectorization
    ├── train_models.py     # Model training & evaluation
    └── utils.py            # Shared helpers
```

## Data

The file `data/amazon_reviews_sample.csv` is a very small, synthetic dataset with columns:

- `review_text`: free-form product review text
- `star_rating`: integer rating from 1 to 5
- `sentiment_label`: `positive`, `negative`, or `neutral`

This is included so that the scripts run out-of-the-box. For more meaningful experiments,
you can replace this file with any public Amazon review dataset (e.g., from SNAP or Kaggle)
as long as the column names are preserved.

## Workflow

1. **Preprocessing**
   - Load raw CSV.
   - Clean and normalize text (e.g., lowercasing, basic token filtering).
   - Use `TfidfVectorizer` to convert text into numerical features.

2. **Model Training**
   - Split data into train and test sets.
   - Train baseline models such as Logistic Regression, Linear SVM, and Random Forest for sentiment.
   - Optionally extend to multi-class classification for star ratings.

3. **Evaluation**
   - Compute accuracy and F1-score (macro-averaged for class imbalance).
   - Inspect model performance and discuss trade-offs.

## How to Run

1. (Optional) Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install numpy pandas scikit-learn matplotlib
```

3. Run preprocessing to build features:

```bash
python src/preprocess.py
```

4. Train and evaluate models:

```bash
python src/train_models.py
```

## GitHub Pages Setup

This project is ready to be hosted via GitHub Pages:

1. Create a new GitHub repository (e.g., `amazon-review-sentiment-ml`).
2. Upload all files or push via git.
3. In repository **Settings → Pages**, enable GitHub Pages from the `main` branch (root).
4. The project page will be served at:

```text
https://<your-username>.github.io/<repo-name>/
```

## Relevance to Applied Science at Amazon

This project demonstrates:

- Working with text data similar to real customer feedback.
- Building an end-to-end NLP pipeline from raw text to evaluated models.
- Comparing baselines and using standard metrics to quantify performance.
- Producing code and documentation that are easy for others to run and extend.

It is intentionally structured to showcase the kind of ownership, experimentation,
and communication expected from an Applied Science intern.
