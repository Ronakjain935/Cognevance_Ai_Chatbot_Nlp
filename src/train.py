"""
Model Training Script for the Cognevance AI Chatbot.

Loads intents from data/intents.json, applies NLP preprocessing, extracts
TF-IDF features, trains a Logistic Regression classifier, evaluates performance,
and saves the trained model, vectorizer, and evaluation metrics.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.preprocess import ensure_nltk_resources, preprocess_text

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "intents.json"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODEL_PATH = MODELS_DIR / "intent_classifier.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = OUTPUTS_DIR / "training_metrics.txt"


def load_dataset(data_path: Path = DATA_PATH) -> Tuple[List[str], List[str], Dict]:
    """Load training patterns, intent tags, and raw intent dictionary from JSON."""
    with open(data_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    texts: List[str] = []
    labels: List[str] = []

    for intent in data.get("intents", []):
        tag = intent["tag"]
        for pattern in intent.get("patterns", []):
            processed = preprocess_text(pattern)
            if processed:
                texts.append(processed)
                labels.append(tag)

    return texts, labels, data


def train_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
    metrics_path: Path = METRICS_PATH,
) -> Dict[str, object]:
    """Train, evaluate, and persist the TF-IDF + Logistic Regression chatbot model."""
    ensure_nltk_resources()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    texts, labels, _ = load_dataset(data_path)
    if not texts:
        raise ValueError("No training patterns found in intents.json.")

    # Split into 80% training and 20% testing while keeping class balance
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # Convert preprocessed text into TF-IDF feature vectors (unigrams + bigrams)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)

    # Train Logistic Regression classifier on the evaluation split
    eval_classifier = LogisticRegression(
        max_iter=1000,
        C=3.0,
        random_state=42,
    )
    eval_classifier.fit(X_train_vec, y_train)

    y_pred = eval_classifier.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    # Refit vectorizer and classifier on 100% of patterns for production inference
    # so the deployed chatbot benefits from every training example.
    full_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_full_vec = full_vectorizer.fit_transform(texts)
    final_classifier = LogisticRegression(
        max_iter=1000,
        C=3.0,
        random_state=42,
    )
    final_classifier.fit(X_full_vec, labels)

    joblib.dump(final_classifier, model_path)
    joblib.dump(full_vectorizer, vectorizer_path)

    summary = (
        f"Total patterns: {len(texts)}\n"
        f"Total intents: {len(set(labels))}\n"
        f"Train samples: {len(X_train_text)} | Test samples: {len(X_test_text)}\n"
        f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n\n"
        f"Classification Report (Hold-out Test Split):\n{report}"
    )

    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        metrics_file.write(summary)

    print(summary)
    print(f"Saved model to: {model_path}")
    print(f"Saved vectorizer to: {vectorizer_path}")
    print(f"Saved evaluation report to: {metrics_path}")

    return {
        "accuracy": accuracy,
        "report": report,
        "total_patterns": len(texts),
        "total_intents": len(set(labels)),
    }


if __name__ == "__main__":
    train_model()
