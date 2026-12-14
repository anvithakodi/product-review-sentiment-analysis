import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay,
    confusion_matrix
)
from sklearn.naive_bayes import MultinomialNB
from nltk.stem import PorterStemmer

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "sample_reviews.csv"
OUTPUT_DIR = ROOT / "outputs"
STEMMER = PorterStemmer()
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"no", "nor", "not", "never"}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(
        STEMMER.stem(word)
        for word in text.split()
        if word not in STOP_WORDS and len(word) > 1
    )

def tokenize(text):
    return clean_text(text).split()

def load_dataset(path):
    df = pd.read_csv(path)
    text_col = next(
        (c for c in df.columns if c.lower() in
         {"review", "reviews", "review_text", "text", "content"}), None
    )
    label_col = next(
        (c for c in df.columns if c.lower() in
         {"sentiment", "label", "rating_class"}), None
    )
    if text_col is None or label_col is None:
        raise ValueError(
            "CSV must contain a review_text/review/text column and a "
            "sentiment/label column."
        )
    df = df[[text_col, label_col]].dropna().copy()
    df.columns = ["review", "sentiment"]
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[df["sentiment"].isin(["positive", "negative"])]
    if df.empty or df["sentiment"].nunique() != 2:
        raise ValueError("Dataset must contain both positive and negative labels.")
    return df

def frequent_words(texts, limit=15):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    return counts.most_common(limit)

def main():
    parser = argparse.ArgumentParser(
        description="Product Review Sentiment Analysis"
    )
    parser.add_argument(
        "--data", default=str(DEFAULT_DATA),
        help="Training CSV with review text and sentiment labels"
    )
    parser.add_argument(
        "--test-data", default=None,
        help="Optional separate test CSV. If omitted, a stratified split is used."
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    train_df = load_dataset(args.data)

    if args.test_data:
        test_df = load_dataset(args.test_data)
        X_train, y_train = train_df["review"], train_df["sentiment"]
        X_test, y_test = test_df["review"], test_df["sentiment"]
        print(f"Training reviews: {len(train_df)}")
        print(f"Testing reviews: {len(test_df)}")
    else:
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            train_df["review"], train_df["sentiment"],
            test_size=0.25, random_state=42, stratify=train_df["sentiment"]
        )
        print(f"Training reviews: {len(X_train)}")
        print(f"Testing reviews: {len(X_test)}")

    vectorizer = TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False,
        ngram_range=(1, 2), max_features=5000
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        )
    }
    results = []
    best_name, best_accuracy = None, -1

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        predictions = model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, predictions)
        results.append({"Model": name, "Accuracy": round(accuracy, 4)})
        print(f"\n{name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(classification_report(
            y_test, predictions, labels=["negative", "positive"],
            zero_division=0
        ))
        cm = confusion_matrix(
            y_test, predictions, labels=["negative", "positive"]
        )
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["negative", "positive"]
        )
        disp.plot(cmap="Blues", values_format="d")
        plt.title(f"{name} - Confusion Matrix")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(
            OUTPUT_DIR / f"{safe_name}_confusion_matrix.png", dpi=150
        )
        plt.close()

        if accuracy > best_accuracy:
            best_name, best_accuracy = name, accuracy

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "model_accuracy.csv", index=False
    )
    with open(
        OUTPUT_DIR / "model_comparison.txt", "w", encoding="utf-8"
    ) as f:
        f.write("Model comparison\\n")
        f.write(f"Training dataset: {args.data}\\n")
        f.write(f"Test dataset: {args.test_data or 'stratified split'}\\n")
        for item in results:
            f.write(f"{item['Model']}: {item['Accuracy']:.4f}\\n")
        f.write(f"Best model on this test set: {best_name}\\n")

    for label in ["positive", "negative"]:
        subset = X_train[y_train == label]
        words = frequent_words(subset)
        pd.DataFrame(words, columns=["word", "frequency"]).to_csv(
            OUTPUT_DIR / f"top_{label}_words.csv", index=False
        )
        print(f"\nMost frequent {label} words:")
        print(", ".join(f"{word} ({count})" for word, count in words[:10]))

    print(
        f"\nBest model on this test set: {best_name} "
        f"({best_accuracy:.2%})"
    )
    print(f"Reports and confusion matrices saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
