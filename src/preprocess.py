
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "amazon_reviews_sample.csv"
FEATURES_PATH = ROOT / "data" / "features_sentiment.npz"
LABELS_PATH = ROOT / "data" / "labels_sentiment.csv"
VECTORIZER_PATH = ROOT / "data" / "tfidf_vectorizer.joblib"

def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # basic cleanup: drop rows with missing text
    df = df.dropna(subset=["review_text"])
    return df

def build_tfidf(texts):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        max_features=5000,
        ngram_range=(1, 2),
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer

def main():
    df = load_data(DATA_PATH)
    texts = df["review_text"].astype(str).tolist()
    y = df["sentiment_label"].astype(str)

    X, vectorizer = build_tfidf(texts)

    # Save features and labels
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(X, FEATURES_PATH)
    y.to_csv(LABELS_PATH, index=False)

    # Save vectorizer
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"Saved TF–IDF features to {FEATURES_PATH}")
    print(f"Saved labels to {LABELS_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")

if __name__ == "__main__":
    main()
