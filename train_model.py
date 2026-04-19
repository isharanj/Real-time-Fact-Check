import json
import pickle
import re
import string
from datetime import datetime, timezone

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split


DATASET_PATH = "dataset.csv"
MODEL_PATH = "naive_bayes_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
METADATA_PATH = "model_metadata.json"
RANDOM_STATE = 42


def ensure_nltk_resources():
    for resource in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(resource, quiet=True)


def clean_text(text, stopword_set):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    punctuation_to_remove = string.punctuation.replace("-", "")
    text = text.translate(str.maketrans("", "", punctuation_to_remove))

    preserved_words = {"5g", "covid-19", "nasa", "rover", "perseverance"}
    words = word_tokenize(text)
    filtered = [
        word for word in words if word not in stopword_set or word in preserved_words
    ]
    return " ".join(filtered)


def threshold_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(report["macro avg"]["f1-score"])
    rumor_f1 = float(report["1"]["f1-score"])

    # Weighted objective that favors overall robustness while still emphasizing rumor quality.
    objective = 0.55 * macro_f1 + 0.30 * rumor_f1 + 0.15 * accuracy

    return {
        "threshold": float(threshold),
        "objective": float(objective),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "rumor_precision": float(report["1"]["precision"]),
        "rumor_recall": float(report["1"]["recall"]),
        "rumor_f1": rumor_f1,
        "true_precision": float(report["0"]["precision"]),
        "true_recall": float(report["0"]["recall"]),
        "true_f1": float(report["0"]["f1-score"]),
    }


def find_best_threshold(y_true, y_prob):
    best = None
    for threshold in np.linspace(0.1, 0.9, 161):
        metrics = threshold_metrics(y_true, y_prob, threshold)
        if best is None or metrics["objective"] > best["objective"]:
            best = metrics
    return best


def train_and_validate(X_train, y_train, X_val, y_val, config):
    vectorizer = TfidfVectorizer(**config["vectorizer"])
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    model = LogisticRegression(
        max_iter=4000,
        solver="lbfgs",
        class_weight=config["class_weight"],
        C=config["C"],
    )
    model.fit(X_train_tfidf, y_train)

    val_prob = model.predict_proba(X_val_tfidf)[:, 1]
    best_val = find_best_threshold(y_val.to_numpy(), val_prob)

    return model, vectorizer, best_val


def round_metrics(metrics):
    rounded = {}
    for key, value in metrics.items():
        if isinstance(value, float):
            rounded[key] = round(value, 6)
        else:
            rounded[key] = value
    return rounded


def main():
    ensure_nltk_resources()

    df = pd.read_csv(DATASET_PATH)
    df = df.rename(columns={"is_rumor": "label"})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    stopword_set = set(stopwords.words("english"))
    df["model_text"] = df["text"].fillna("").apply(
        lambda value: clean_text(value, stopword_set)
    )

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        df["model_text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.125,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    candidate_configs = [
        {
            "name": "word12_20k_balanced_c1",
            "vectorizer": {
                "max_features": 20000,
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.98,
                "sublinear_tf": True,
            },
            "class_weight": "balanced",
            "C": 1.0,
        },
        {
            "name": "word12_30k_balanced_c2",
            "vectorizer": {
                "max_features": 30000,
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.98,
                "sublinear_tf": True,
            },
            "class_weight": "balanced",
            "C": 2.0,
        },
        {
            "name": "word12_40k_balanced_c2",
            "vectorizer": {
                "max_features": 40000,
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.99,
                "sublinear_tf": True,
            },
            "class_weight": "balanced",
            "C": 2.0,
        },
        {
            "name": "word13_40k_balanced_c1",
            "vectorizer": {
                "max_features": 40000,
                "ngram_range": (1, 3),
                "min_df": 2,
                "max_df": 0.98,
                "sublinear_tf": True,
            },
            "class_weight": "balanced",
            "C": 1.0,
        },
        {
            "name": "word12_30k_none_c1",
            "vectorizer": {
                "max_features": 30000,
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.98,
                "sublinear_tf": True,
            },
            "class_weight": None,
            "C": 1.0,
        },
        {
            "name": "word12_30k_none_c2",
            "vectorizer": {
                "max_features": 30000,
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.98,
                "sublinear_tf": True,
            },
            "class_weight": None,
            "C": 2.0,
        },
        {
            "name": "word13_40k_none_c1",
            "vectorizer": {
                "max_features": 40000,
                "ngram_range": (1, 3),
                "min_df": 2,
                "max_df": 0.98,
                "sublinear_tf": True,
            },
            "class_weight": None,
            "C": 1.0,
        },
    ]

    best_run = None
    for config in candidate_configs:
        _, _, val_metrics = train_and_validate(X_train, y_train, X_val, y_val, config)
        print(
            f"[{config['name']}] "
            f"obj={val_metrics['objective']:.4f} "
            f"macro_f1={val_metrics['macro_f1']:.4f} "
            f"rumor_f1={val_metrics['rumor_f1']:.4f} "
            f"threshold={val_metrics['threshold']:.3f}"
        )

        if best_run is None or val_metrics["objective"] > best_run["val_metrics"]["objective"]:
            best_run = {
                "config": config,
                "val_metrics": val_metrics,
            }

    best_config = best_run["config"]
    best_threshold = best_run["val_metrics"]["threshold"]

    print("\nSelected config:", best_config["name"])
    print("Validation metrics:", round_metrics(best_run["val_metrics"]))

    final_vectorizer = TfidfVectorizer(**best_config["vectorizer"])
    X_train_val_tfidf = final_vectorizer.fit_transform(X_train_val)
    X_test_tfidf = final_vectorizer.transform(X_test)

    final_model = LogisticRegression(
        max_iter=4000,
        solver="lbfgs",
        class_weight=best_config["class_weight"],
        C=best_config["C"],
    )
    final_model.fit(X_train_val_tfidf, y_train_val)

    test_prob = final_model.predict_proba(X_test_tfidf)[:, 1]
    test_metrics = threshold_metrics(y_test.to_numpy(), test_prob, best_threshold)

    test_pred = (test_prob >= best_threshold).astype(int)
    print("\nFinal test classification report:")
    print(classification_report(y_test, test_pred, zero_division=0))

    with open(MODEL_PATH, "wb") as model_file:
        pickle.dump(final_model, model_file)
    with open(VECTORIZER_PATH, "wb") as vectorizer_file:
        pickle.dump(final_vectorizer, vectorizer_file)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "LogisticRegression",
        "feature_mode": "topic_agnostic_clean_text",
        "decision_threshold": float(best_threshold),
        "dataset_rows": int(len(df)),
        "class_distribution": {
            "0": int((df["label"] == 0).sum()),
            "1": int((df["label"] == 1).sum()),
        },
        "selected_config": {
            "name": best_config["name"],
            "vectorizer": best_config["vectorizer"],
            "class_weight": best_config["class_weight"],
            "C": best_config["C"],
        },
        "validation_metrics": round_metrics(best_run["val_metrics"]),
        "test_metrics": round_metrics(test_metrics),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    print("\nSaved tuned model artifacts and metadata.")


if __name__ == "__main__":
    main()
