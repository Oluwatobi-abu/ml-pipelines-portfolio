"""
Spam Detection Pipeline
========================
NLP text classification pipeline.
Models: Naive Bayes, Logistic Regression, SVM (selectable).

Author : Oluwatobi-abu
Project: ML Pipelines Portfolio
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, ConfusionMatrixDisplay
)


# ─────────────────────────────────────────────
# CUSTOM TRANSFORMERS
# ─────────────────────────────────────────────

class TextCleaner(BaseEstimator, TransformerMixin):
    """
    Lowercase, remove punctuation, digits, extra whitespace.
    Accepts a Series or list of strings.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [self._clean(text) for text in X]

    @staticmethod
    def _clean(text):
        text = str(text).lower()
        text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
        text = re.sub(r"\d+", " ", text)                      # digits
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        return text


class LabelEncoder(BaseEstimator, TransformerMixin):
    """Encode 'ham'/'spam' → 0/1."""

    MAPPING = {"ham": 0, "spam": 1}

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.Series(X).map(self.MAPPING).fillna(0).astype(int).values


# ─────────────────────────────────────────────
# MODELS REGISTRY
# ─────────────────────────────────────────────

MODELS = {
    "naive_bayes":          MultinomialNB(alpha=0.1),
    "logistic_regression":  LogisticRegression(max_iter=1000, C=1.0),
    "svm":                  LinearSVC(C=1.0, max_iter=2000),
}


# ─────────────────────────────────────────────
# BUILD PIPELINE
# ─────────────────────────────────────────────

def build_pipeline(model_name: str = "logistic_regression"):
    if model_name not in MODELS:
        raise ValueError(f"model_name must be one of {list(MODELS.keys())}")

    return Pipeline(steps=[
        ("text_cleaner",  TextCleaner()),
        ("tfidf",         TfidfVectorizer(
                              ngram_range=(1, 2),
                              max_features=10_000,
                              sublinear_tf=True
                          )),
        ("classifier",    MODELS[model_name]),
    ])


# ─────────────────────────────────────────────
# EVALUATION HELPERS
# ─────────────────────────────────────────────

def evaluate(pipeline, X_test, y_test, model_name):
    y_pred = pipeline.predict(X_test)

    print(f"\n{'─'*45}")
    print(f"  Results — {model_name.upper()}")
    print(f"{'─'*45}")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

    # ROC-AUC (only if predict_proba is available)
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        print(f"ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ham", "Spam"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(f"spam_{model_name}_cm.png", dpi=150, bbox_inches="tight")
    print(f"[Plot] Saved → spam_{model_name}_cm.png")
    plt.show()


def compare_models(X_train, y_train):
    """Run 5-fold CV on all models and print a comparison bar chart."""
    print("\n[Model Comparison] 5-Fold Cross-Validation (F1-macro)")
    results = {}
    for name in MODELS:
        pipe = build_pipeline(name)
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro")
        results[name] = scores.mean()
        print(f"  {name:<25} → mean F1 = {scores.mean():.4f} ± {scores.std():.4f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(list(results.keys()), list(results.values()), color=sns.color_palette("coolwarm", len(results)))
    ax.set_xlabel("Mean F1-Macro (5-Fold CV)")
    ax.set_title("Spam Detection — Model Comparison")
    ax.set_xlim(0, 1)
    plt.tight_layout()
    plt.savefig("spam_model_comparison.png", dpi=150, bbox_inches="tight")
    print("[Plot] Saved → spam_model_comparison.png")
    plt.show()

    best = max(results, key=results.get)
    print(f"\n[Best Model] → {best} (F1 = {results[best]:.4f})")
    return best


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run(csv_path: str, text_col: str = "text", label_col: str = "label",
        model_name: str = "auto"):
    """
    Parameters
    ----------
    csv_path   : path to CSV with text + label columns
    text_col   : column containing raw message text
    label_col  : column with 'ham'/'spam' labels
    model_name : 'naive_bayes' | 'logistic_regression' | 'svm' | 'auto'
    """
    print("=" * 55)
    print("  Spam Detection Pipeline")
    print("=" * 55)

    df = pd.read_csv(csv_path, encoding="latin-1")
    # Keep only relevant columns (handles UCI SMS Spam dataset format)
    df = df[[label_col, text_col]].dropna()
    print(f"[Load] {len(df):,} samples | Spam: {(df[label_col]=='spam').sum()} | Ham: {(df[label_col]=='ham').sum()}")

    X = df[text_col].values
    label_enc = LabelEncoder()
    y = label_enc.transform(df[label_col].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if model_name == "auto":
        model_name = compare_models(X_train, y_train)

    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)

    evaluate(pipeline, X_test, y_test, model_name)

    return pipeline


if __name__ == "__main__":
    import sys
    csv  = sys.argv[1] if len(sys.argv) > 1 else "spam_ham_dataset.csv"
    model = sys.argv[2] if len(sys.argv) > 2 else "auto"
    run(csv, model_name=model)
