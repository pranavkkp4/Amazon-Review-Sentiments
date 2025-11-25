
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "features_sentiment.npz"
LABELS_PATH = ROOT / "data" / "labels_sentiment.csv"

def load_features_and_labels():
    X = joblib.load(FEATURES_PATH)
    y = pd.read_csv(LABELS_PATH)["sentiment_label"]
    return X, y

def evaluate_model(model, X_train, X_test, y_train, y_test, name: str):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    print(f"=== {name} ===")
    print(f"Accuracy: {acc:.3f}")
    print(f"F1 (macro): {f1_macro:.3f}")
    print()

def main():
    X, y = load_features_and_labels()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000)),
        ("Linear SVM", LinearSVC()),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=42)),
    ]

    for name, model in models:
        evaluate_model(model, X_train, X_test, y_train, y_test, name)

if __name__ == "__main__":
    main()
