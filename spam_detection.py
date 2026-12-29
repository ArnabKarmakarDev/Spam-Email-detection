from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "spam.csv"
MODEL_PATH = SCRIPT_DIR / "spam_model.joblib"
LABELS = {"ham": 0, "spam": 1}


def load_data(path: Path = DATA_PATH) -> tuple[pd.Series, pd.Series]:
    data = pd.read_csv(path, encoding="latin-1", usecols=["v1", "v2"])
    data = data.rename(columns={"v1": "label", "v2": "message"})
    data = data.dropna(subset=["label", "message"])
    data["label"] = data["label"].str.strip().str.lower().map(LABELS)

    if data["label"].isna().any():
        raise ValueError("The dataset contains labels other than 'ham' and 'spam'.")

    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["message"].ne("")]
    data = data.drop_duplicates(subset=["message"], keep="first")

    return data["message"].astype(str), data["label"].astype(int)


def train_model(
    messages: pd.Series,
    labels: pd.Series,
) -> tuple[TfidfVectorizer, LogisticRegression, float, str]:
    accuracy, report = evaluate_model(messages, labels)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    x_full_tfidf = vectorizer.fit_transform(messages)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    model.fit(x_full_tfidf, labels)
    return vectorizer, model, accuracy, report


def evaluate_model(
    messages: pd.Series,
    labels: pd.Series,
) -> tuple[float, str]:
    x_train, x_test, y_train, y_test = train_test_split(
        messages,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    model.fit(x_train_tfidf, y_train)

    predictions = model.predict(x_test_tfidf)
    accuracy = float(accuracy_score(y_test, predictions))
    report = cast(str, classification_report(
        y_test,
        predictions,
        target_names=["ham", "spam"],
        zero_division=0,
    ))
    return accuracy, report


def cross_validate(messages: pd.Series, labels: pd.Series) -> float:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    features = vectorizer.fit_transform(messages)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, features, labels, cv=folds, scoring="f1_macro")
    return float(scores.mean())


def save_model(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    accuracy: float,
    path: Path = MODEL_PATH,
) -> None:
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "model": model,
            "accuracy": accuracy,
            "version": 2,
        },
        path,
    )


def load_model(path: Path = MODEL_PATH) -> tuple[TfidfVectorizer, LogisticRegression, float]:
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found: {path}")

    state = joblib.load(path)
    return state["vectorizer"], state["model"], float(state["accuracy"])


def classify_message(
    message: str,
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
) -> tuple[str, float]:
    clean_message = message.strip()
    if not clean_message:
        raise ValueError("Please enter a message to classify.")

    features = vectorizer.transform([clean_message])
    prediction = int(model.predict(features)[0])
    spam_probability = float(model.predict_proba(features)[0][LABELS["spam"]])
    return ("SPAM" if prediction == 1 else "HAM"), spam_probability


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and use a spam email/message detector."
    )
    parser.add_argument(
        "--text",
        help="Classify this message directly instead of opening an interactive prompt.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Print the test accuracy and classification report.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain and save the model even if a saved model exists.",
    )
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="Run 5-fold stratified cross-validation using macro F1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    messages, labels = load_data()

    model_exists = MODEL_PATH.exists()
    data_is_newer = MODEL_PATH.exists() and DATA_PATH.stat().st_mtime > MODEL_PATH.stat().st_mtime

    if model_exists and not args.retrain and not data_is_newer:
        vectorizer, model, accuracy = load_model()
        _, report = evaluate_model(messages, labels)
    else:
        vectorizer, model, accuracy, report = train_model(messages, labels)
        save_model(vectorizer, model, accuracy)
        print("Model trained and saved.")

    if args.cross_validate:
        cross_validation_score = cross_validate(messages, labels)
        print(f"5-fold cross-validation macro F1: {cross_validation_score:.2%}")

    if args.evaluate:
        print(f"Test accuracy: {accuracy:.2%}")
        print(report)

    if args.text is not None:
        result, spam_probability = classify_message(args.text, vectorizer, model)
        print(f"Prediction: {result}")
        print(f"Spam probability: {spam_probability:.2%}")
        return

    if not args.evaluate:
        print(f"Model trained successfully (test accuracy: {accuracy:.2%}).")

    while True:
        try:
            message = input("\nEnter your email/message (or press Enter to quit): ").strip()
            if not message:
                break
            result, spam_probability = classify_message(message, vectorizer, model)
            print(f"Prediction: {result}")
            print(f"Spam probability: {spam_probability:.2%}")
        except KeyboardInterrupt:
            print("\nExiting.")
            break


if __name__ == "__main__":
    main()
