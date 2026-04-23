"""
Titanic Survival Prediction Pipeline
======================================
Binary classification with feature engineering,
imputation, encoding, scaling, and model selection.

Author : Oluwatobi-abu
Project: ML Pipelines Portfolio
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)


# ─────────────────────────────────────────────
# CUSTOM TRANSFORMERS
# ─────────────────────────────────────────────

class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Creates domain-specific features before the main pipeline:
      - FamilySize = SibSp + Parch + 1
      - IsAlone    = 1 if FamilySize == 1
      - Title      = extracted from Name (Mr, Mrs, Miss, etc.)
      - AgeBand    = binned Age (Child/Teen/Adult/Senior)
    """

    TITLE_MAP = {
        "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
        "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare",
        "Mlle": "Miss", "Countess": "Rare", "Ms": "Miss", "Lady": "Rare",
        "Jonkheer": "Rare", "Don": "Rare", "Dona": "Rare", "Capt": "Rare",
        "Sir": "Rare", "Mme": "Mrs",
    }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Family features
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)

        # Title extraction
        if "Name" in X.columns:
            X["Title"] = (
                X["Name"]
                .str.extract(r" ([A-Za-z]+)\.", expand=False)
                .map(self.TITLE_MAP)
                .fillna("Rare")
            )
        else:
            X["Title"] = "Mr"  # fallback

        # Age band
        X["AgeBand"] = pd.cut(
            X["Age"].fillna(X["Age"].median()),
            bins=[0, 12, 18, 60, 100],
            labels=["Child", "Teen", "Adult", "Senior"]
        ).astype(str)

        # Drop columns not needed downstream
        drop_cols = [c for c in ["Name", "Ticket", "Cabin", "PassengerId"] if c in X.columns]
        X.drop(columns=drop_cols, inplace=True)

        return X


# ─────────────────────────────────────────────
# COLUMN GROUPS
# ─────────────────────────────────────────────

NUMERIC_FEATURES  = ["Age", "Fare", "FamilySize", "SibSp", "Parch", "IsAlone"]
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title", "AgeBand", "Pclass"]


def build_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_pipe,      NUMERIC_FEATURES),
        ("cat", categorical_pipe,  CATEGORICAL_FEATURES),
    ])


# ─────────────────────────────────────────────
# MODELS REGISTRY
# ─────────────────────────────────────────────

MODELS = {
    "logistic_regression": LogisticRegression(max_iter=1000, C=1.0),
    "random_forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "gradient_boosting":   GradientBoostingClassifier(n_estimators=150, random_state=42),
}


def build_pipeline(model_name: str = "random_forest"):
    if model_name not in MODELS:
        raise ValueError(f"model_name must be one of {list(MODELS.keys())}")

    feature_engineer = TitanicFeatureEngineer()
    preprocessor     = build_preprocessor()

    return Pipeline(steps=[
        ("feature_engineer", feature_engineer),
        ("preprocessor",     preprocessor),
        ("classifier",       MODELS[model_name]),
    ])


# ─────────────────────────────────────────────
# EVALUATION HELPERS
# ─────────────────────────────────────────────

def evaluate(pipeline, X_test, y_test, model_name):
    y_pred = pipeline.predict(X_test)

    print(f"\n{'─'*45}")
    print(f"  Results — {model_name.upper()}")
    print(f"{'─'*45}")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    # ROC-AUC
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        print(f"ROC-AUC : {auc:.4f}")

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})", color="#2ecc71")
        plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve — Titanic Survival")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"titanic_{model_name}_roc.png", dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → titanic_{model_name}_roc.png")
        plt.show()

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Not Survived", "Survived"]).plot(ax=ax, cmap="Greens")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(f"titanic_{model_name}_cm.png", dpi=150, bbox_inches="tight")
    print(f"[Plot] Saved → titanic_{model_name}_cm.png")
    plt.show()


def plot_feature_importance(pipeline, model_name):
    clf = pipeline.named_steps["classifier"]
    if not hasattr(clf, "feature_importances_"):
        return

    preprocessor = pipeline.named_steps["preprocessor"]
    num_names     = NUMERIC_FEATURES
    cat_encoder   = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names     = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_features  = num_names + cat_names

    importance_df = (
        pd.DataFrame({"feature": all_features, "importance": clf.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(20)
    )

    plt.figure(figsize=(9, 6))
    sns.barplot(data=importance_df, x="importance", y="feature", palette="viridis")
    plt.title(f"Top 20 Feature Importances — {model_name}")
    plt.tight_layout()
    plt.savefig(f"titanic_{model_name}_feature_importance.png", dpi=150, bbox_inches="tight")
    print(f"[Plot] Saved → titanic_{model_name}_feature_importance.png")
    plt.show()


def compare_models(X_train, y_train):
    print("\n[Model Comparison] 5-Fold CV — Accuracy")
    results = {}
    for name in MODELS:
        pipe = build_pipeline(name)
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
        results[name] = scores.mean()
        print(f"  {name:<25} → {scores.mean():.4f} ± {scores.std():.4f}")

    best = max(results, key=results.get)
    print(f"\n[Best Model] → {best} (Acc = {results[best]:.4f})")
    return best


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run(train_path: str, test_path: str = None, model_name: str = "auto"):
    print("=" * 55)
    print("  Titanic Survival Prediction Pipeline")
    print("=" * 55)

    df = pd.read_csv(train_path)
    print(f"[Load] {len(df):,} rows | Survived: {df['Survived'].sum()} | Not: {(df['Survived']==0).sum()}")

    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if model_name == "auto":
        model_name = compare_models(X_train, y_train)

    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)

    evaluate(pipeline, X_test, y_test, model_name)
    plot_feature_importance(pipeline, model_name)

    # Optional: generate Kaggle submission
    if test_path:
        df_test = pd.read_csv(test_path)
        ids = df_test["PassengerId"] if "PassengerId" in df_test.columns else None
        preds = pipeline.predict(df_test)
        submission = pd.DataFrame({"PassengerId": ids, "Survived": preds})
        submission.to_csv("titanic_submission.csv", index=False)
        print("[Save] Kaggle submission → titanic_submission.csv")

    return pipeline


if __name__ == "__main__":
    import sys
    train = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
    test  = sys.argv[2] if len(sys.argv) > 2 else None
    model = sys.argv[3] if len(sys.argv) > 3 else "auto"
    run(train, test, model)
