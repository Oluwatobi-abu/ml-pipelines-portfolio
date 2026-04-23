"""
FIFA 21 Data Cleaning Pipeline
================================
Handles: currency values, height/weight formats,
         star characters, contract dates, and visualizations.

Author : Oluwatobi-abu
Project: ML Pipelines Portfolio
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


# ─────────────────────────────────────────────
# CUSTOM TRANSFORMERS
# ─────────────────────────────────────────────

class CurrencyConverter(BaseEstimator, TransformerMixin):
    """Convert Value, Wage, Release Clause columns from '€110M' → float."""

    COLS = ["Value", "Wage", "Release Clause"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.COLS:
            if col in X.columns:
                X[col] = X[col].apply(self._parse_currency)
        return X

    @staticmethod
    def _parse_currency(val):
        if pd.isna(val) or val == "":
            return np.nan
        val = str(val).replace("€", "").replace(",", "").strip()
        if val.endswith("M"):
            return float(val[:-1]) * 1_000_000
        if val.endswith("K"):
            return float(val[:-1]) * 1_000
        try:
            return float(val)
        except ValueError:
            return np.nan


class HeightWeightConverter(BaseEstimator, TransformerMixin):
    """
    Height: '5\'9"'  → cm (float)
    Weight: '154lbs' → kg (float)
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "Height" in X.columns:
            X["Height_cm"] = X["Height"].apply(self._height_to_cm)
            X.drop(columns=["Height"], inplace=True)
        if "Weight" in X.columns:
            X["Weight_kg"] = X["Weight"].apply(self._weight_to_kg)
            X.drop(columns=["Weight"], inplace=True)
        return X

    @staticmethod
    def _height_to_cm(val):
        if pd.isna(val):
            return np.nan
        val = str(val).strip()
        match = re.match(r"(\d+)'(\d+)\"?", val)
        if match:
            feet, inches = int(match.group(1)), int(match.group(2))
            return round((feet * 30.48) + (inches * 2.54), 2)
        if "cm" in val:
            return float(val.replace("cm", "").strip())
        return np.nan

    @staticmethod
    def _weight_to_kg(val):
        if pd.isna(val):
            return np.nan
        val = str(val).strip()
        if "lbs" in val:
            return round(float(val.replace("lbs", "").strip()) * 0.453592, 2)
        if "kg" in val:
            return float(val.replace("kg", "").strip())
        return np.nan


class StarCharacterRemover(BaseEstimator, TransformerMixin):
    """Strip ★ / ☆ characters from W/F, SM, IR columns → int."""

    STAR_COLS = ["W/F", "SM", "IR"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.STAR_COLS:
            if col in X.columns:
                X[col] = (
                    X[col]
                    .astype(str)
                    .str.replace(r"[★☆\s]", "", regex=True)
                    .replace("nan", np.nan)
                    .astype(float)
                )
        return X


class ContractDateParser(BaseEstimator, TransformerMixin):
    """
    'Contract Valid Until' → integer year.
    Handles '2024', 'Jun 30, 2024', 'Free', 'Loan'.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        col = "Contract Valid Until"
        if col in X.columns:
            X[col] = X[col].apply(self._extract_year)
        return X

    @staticmethod
    def _extract_year(val):
        if pd.isna(val):
            return np.nan
        val = str(val).strip()
        match = re.search(r"\b(20\d{2}|19\d{2})\b", val)
        if match:
            return int(match.group(1))
        return np.nan


class DropDuplicatesAndNulls(BaseEstimator, TransformerMixin):
    """Drop duplicate rows and rows missing critical identifiers."""

    def __init__(self, id_cols=None, null_threshold=0.5):
        self.id_cols = id_cols or ["ID", "Name"]
        self.null_threshold = null_threshold

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        before = len(X)
        X.drop_duplicates(inplace=True)

        # Drop cols with > threshold missing values
        thresh = int(len(X) * self.null_threshold)
        X.dropna(axis=1, thresh=thresh, inplace=True)

        # Drop rows missing ID cols
        id_present = [c for c in self.id_cols if c in X.columns]
        if id_present:
            X.dropna(subset=id_present, inplace=True)

        print(f"[DropDuplicatesAndNulls] Removed {before - len(X)} rows.")
        return X


# ─────────────────────────────────────────────
# VISUALISATION HELPERS
# ─────────────────────────────────────────────

def plot_value_distribution(df, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("FIFA 21 — Player Value Distribution", fontsize=14, fontweight="bold")

    if "Value" in df.columns:
        sns.histplot(df["Value"].dropna() / 1e6, bins=40, kde=True, ax=axes[0], color="#00d4ff")
        axes[0].set_title("Market Value (€M)")
        axes[0].set_xlabel("Value (Millions €)")

    if "Overall" in df.columns:
        sns.histplot(df["Overall"].dropna(), bins=30, kde=True, ax=axes[1], color="#ff6b6b")
        axes[1].set_title("Overall Rating Distribution")
        axes[1].set_xlabel("Overall Rating")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {save_path}")
    plt.show()


def plot_top_players(df, n=10, save_path=None):
    if "Value" not in df.columns or "Name" not in df.columns:
        print("[Plot] Missing 'Value' or 'Name' column — skipping.")
        return

    top = df.nlargest(n, "Value")[["Name", "Value"]].copy()
    top["Value_M"] = top["Value"] / 1e6

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top["Name"], top["Value_M"], color=sns.color_palette("viridis", n))
    ax.set_xlabel("Market Value (€M)")
    ax.set_title(f"Top {n} Most Valuable Players")
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# BUILD PIPELINE
# ─────────────────────────────────────────────

def build_pipeline():
    return Pipeline(steps=[
        ("drop_dupes_nulls",   DropDuplicatesAndNulls()),
        ("currency",           CurrencyConverter()),
        ("height_weight",      HeightWeightConverter()),
        ("star_chars",         StarCharacterRemover()),
        ("contract_dates",     ContractDateParser()),
    ])


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run(csv_path: str, output_path: str = "fifa21_cleaned.csv"):
    print("=" * 55)
    print("  FIFA 21 Data Cleaning Pipeline")
    print("=" * 55)

    df = pd.read_csv(csv_path, low_memory=False)
    print(f"[Load] {len(df):,} rows × {df.shape[1]} cols loaded from '{csv_path}'")

    pipeline = build_pipeline()
    df_clean = pipeline.fit_transform(df)

    df_clean.to_csv(output_path, index=False)
    print(f"\n[Save] Cleaned data → '{output_path}'")
    print(f"[Done] Final shape: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} cols\n")

    # Visualisations
    plot_value_distribution(df_clean, save_path="fifa21_value_dist.png")
    plot_top_players(df_clean, n=10, save_path="fifa21_top_players.png")

    return df_clean


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else "fifa21_cleaned.csv"
    run(csv)
