"""
Boston Housing Price Prediction Pipeline
==========================================
Matches notebook exactly:
  - 10 regression models
  - MinMaxScaler
  - 20-fold cross-validation
  - Box-whisker model comparison plot
  - Baseline (RM only) and two-feature (RM + LSTAT) models
  - Full EDA: distribution, heatmap, scatter plots
  - Feature importance (Random Forest)
  - Final summary table

Author : Oluwatobi-abu
Project: ML Pipelines Portfolio
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import (
    AdaBoostRegressor, GradientBoostingRegressor,
    RandomForestRegressor, ExtraTreesRegressor
)
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# ─────────────────────────────────────────────
# FEATURE NAMES
# ─────────────────────────────────────────────

FEATURE_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX",
    "RM", "AGE", "DIS", "RAD", "TAX",
    "PTRATIO", "B", "LSTAT"
]

# ─────────────────────────────────────────────
# MODELS REGISTRY  (matches notebook exactly)
# ─────────────────────────────────────────────

MODELS = {
    "Linear":        LinearRegression(),
    "Lasso":         Lasso(),
    "ElasticNet":    ElasticNet(),
    "KNN":           KNeighborsRegressor(),
    "DecisionTree":  DecisionTreeRegressor(),
    "SVR":           SVR(),
    "AdaBoost":      AdaBoostRegressor(),
    "GradientBoost": GradientBoostingRegressor(),
    "RandomForest":  RandomForestRegressor(),
    "ExtraTrees":    ExtraTreesRegressor(),
}


# ─────────────────────────────────────────────
# PIPELINE BUILDER
# ─────────────────────────────────────────────

def build_pipeline(model_name: str):
    """
    Build a simple sklearn Pipeline:
      impute (median) → MinMaxScaler → model
    Scaler matches notebook (MinMaxScaler, range [0,1]).
    """
    if model_name not in MODELS:
        raise ValueError(f"model_name must be one of {list(MODELS.keys())}")

    return Pipeline(steps=[
        ("imputer",  SimpleImputer(strategy="median")),
        ("scaler",   MinMaxScaler()),
        ("model",    MODELS[model_name]),
    ])


# ─────────────────────────────────────────────
# EDA HELPERS
# ─────────────────────────────────────────────

def plot_target_distribution(boston):
    """Distribution of MEDV with mean/median lines."""
    sns.set(rc={"figure.figsize": (10, 6)})
    sns.histplot(boston["MEDV"], bins=25, kde=True, color="steelblue")
    plt.title("Distribution of Median House Prices (MEDV)", fontsize=13, fontweight="bold")
    plt.xlabel("Median House Value ($1000s)")
    plt.ylabel("Frequency")
    plt.axvline(boston["MEDV"].mean(),   color="red",    linestyle="--",
                label=f"Mean: ${boston['MEDV'].mean():.1f}k")
    plt.axvline(boston["MEDV"].median(), color="orange", linestyle="--",
                label=f"Median: ${boston['MEDV'].median():.1f}k")
    plt.legend()
    plt.tight_layout()
    plt.savefig("boston_target_distribution.png", dpi=150, bbox_inches="tight")
    print(f"[Plot] Saved → boston_target_distribution.png")
    print(f"  Skewness : {boston['MEDV'].skew():.3f}")
    print(f"  Mean     : ${boston['MEDV'].mean():.2f}k")
    print(f"  Median   : ${boston['MEDV'].median():.2f}k")
    plt.show()


def plot_correlation_heatmap(boston):
    """Full annotated correlation heatmap."""
    plt.figure(figsize=(12, 9))
    corr = boston.corr().round(2)
    sns.heatmap(data=corr, annot=True, cmap="coolwarm", linewidths=0.5, fmt=".2f")
    plt.title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("boston_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    print("[Plot] Saved → boston_correlation_heatmap.png")
    print("\nTop correlations with MEDV:")
    print(corr["MEDV"].sort_values(ascending=False).to_string())
    plt.show()


def plot_key_features(boston):
    """Scatter plots of LSTAT and RM vs MEDV with trend lines."""
    plt.figure(figsize=(14, 5))
    features = ["LSTAT", "RM"]
    target   = boston["MEDV"]

    for i, col in enumerate(features):
        plt.subplot(1, 2, i + 1)
        plt.scatter(boston[col], target, alpha=0.5, color="steelblue",
                    edgecolors="white", linewidth=0.3)
        plt.title(f"{col} vs MEDV", fontweight="bold")
        plt.xlabel(col)
        plt.ylabel("MEDV ($1000s)")
        z = np.polyfit(boston[col], target, 1)
        p = np.poly1d(z)
        plt.plot(sorted(boston[col]), p(sorted(boston[col])),
                 "r--", linewidth=1.5, label="Trend")
        plt.legend()

    plt.suptitle("Key Feature Relationships with House Price",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("boston_key_features.png", dpi=150, bbox_inches="tight")
    print("[Plot] Saved → boston_key_features.png")
    plt.show()


# ─────────────────────────────────────────────
# BASELINE MODELS
# ─────────────────────────────────────────────

def run_baseline_models(boston):
    """Reproduce notebook Sections 5 & 6: RM-only and RM+LSTAT baselines."""
    print("\n" + "=" * 55)
    print("  BASELINE MODELS")
    print("=" * 55)

    # --- Baseline 1: RM only ---
    X_rooms = np.array(boston["RM"]).reshape(-1, 1)
    y_price = np.array(boston["MEDV"]).reshape(-1, 1)

    X_train_1, X_test_1, Y_train_1, Y_test_1 = train_test_split(
        X_rooms, y_price, test_size=0.2, random_state=5
    )
    model_1 = LinearRegression()
    model_1.fit(X_train_1, Y_train_1)
    y_pred_1 = model_1.predict(X_train_1)
    rmse_1 = np.sqrt(mean_squared_error(Y_train_1, y_pred_1))
    r2_1   = r2_score(Y_train_1, y_pred_1)

    print(f"\n--- Baseline: Linear Regression (RM only) ---")
    print(f"  Training RMSE : {rmse_1:.4f}")
    print(f"  Training R²   : {r2_1:.4f}  ({r2_1*100:.1f}% variance explained)")

    # --- Baseline 2: RM + LSTAT ---
    X_two = pd.DataFrame(
        np.c_[boston["LSTAT"], boston["RM"]], columns=["LSTAT", "RM"]
    )
    Y = boston["MEDV"]
    X_train_2, X_test_2, Y_train_2, Y_test_2 = train_test_split(
        X_two, Y, test_size=0.2, random_state=5
    )
    model_2 = LinearRegression()
    model_2.fit(X_train_2, Y_train_2)
    y_pred_2 = model_2.predict(X_train_2)
    rmse_2 = np.sqrt(mean_squared_error(Y_train_2, y_pred_2))
    r2_2   = r2_score(Y_train_2, y_pred_2)

    print(f"\n--- Two-Feature Model: Linear Regression (RM + LSTAT) ---")
    print(f"  Training RMSE : {rmse_2:.4f}")
    print(f"  Training R²   : {r2_2:.4f}")
    print(f"  Improvement   : R² increased by {(r2_2 - r2_1)*100:.1f} pp over baseline")

    return r2_1, r2_2


# ─────────────────────────────────────────────
# CROSS-VALIDATION + BOX-WHISKER PLOT
# ─────────────────────────────────────────────

def run_kfold_comparison(X_train, Y_train, folds: int = 20):
    """
    20-fold CV on all 10 models → box-whisker comparison plot.
    Matches notebook Section 7.4 & 7.5 exactly.
    """
    print(f"\n{'─'*50}")
    print(f"  {folds}-Fold Cross-Validation (neg_mean_squared_error)")
    print(f"{'─'*50}")
    print(f"  {'Model':<16} {'Mean MSE':>10} {'Std Dev':>10}")
    print("  " + "-" * 38)

    model_results = []
    model_names   = []

    for name, model in MODELS.items():
        pipe    = build_pipeline(name)
        kfold   = KFold(n_splits=folds, shuffle=True, random_state=42)
        results = cross_val_score(pipe, X_train, Y_train,
                                  cv=kfold, scoring="neg_mean_squared_error")
        mse_scores = -results
        model_results.append(mse_scores)
        model_names.append(name)
        print(f"  {name:<16} {mse_scores.mean():>10.3f} {mse_scores.std():>10.3f}")

    # Box-Whisker Plot
    plt.figure(figsize=(12, 7))
    plt.suptitle(f"Regression Models — MSE Comparison ({folds}-Fold CV)",
                 fontsize=13, fontweight="bold")
    ax = plt.subplot(111)
    bp = ax.boxplot(model_results, patch_artist=True)

    colours = ["#4472C4", "#70AD47", "#ED7D31", "#FFC000", "#9E480E",
               "#264478", "#A9D18E", "#FF0000", "#002060", "#548235"]
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.7)

    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("Mean Squared Error (MSE)", fontsize=11)
    ax.set_xlabel("Regression Model", fontsize=11)
    plt.tight_layout()
    plt.savefig("boston_model_boxplot.png", dpi=150, bbox_inches="tight")
    print(f"\n[Plot] Saved → boston_model_boxplot.png")
    plt.show()

    return model_results, model_names


# ─────────────────────────────────────────────
# FINAL TEST-SET EVALUATION
# ─────────────────────────────────────────────

def evaluate_all_models(X_train, X_test, Y_train, Y_test):
    """
    Train every model on full train set, evaluate on test set.
    Matches notebook Section 8.
    """
    print(f"\n{'─'*55}")
    print(f"  Final Evaluation on Test Set")
    print(f"{'─'*55}")
    print(f"  {'Model':<16} {'R²':>8} {'RMSE':>8} {'MAE':>8}")
    print("  " + "-" * 44)

    final_results = {}

    for name, model in MODELS.items():
        pipe = build_pipeline(name)
        pipe.fit(X_train, Y_train)
        y_pred = pipe.predict(X_test)

        r2   = r2_score(Y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(Y_test, y_pred))
        mae  = np.mean(np.abs(Y_test - y_pred))

        final_results[name] = {"R2": r2, "RMSE": rmse, "MAE": mae,
                                "y_pred": y_pred, "pipe": pipe}
        print(f"  {name:<16} {r2:>8.4f} {rmse:>8.4f} {mae:>8.4f}")

    # Best model by R²
    best_name = max(final_results, key=lambda k: final_results[k]["R2"])
    best      = final_results[best_name]
    print(f"\n  ✅ Best Model : {best_name}")
    print(f"     R²   = {best['R2']:.4f}  ({best['R2']*100:.1f}% variance explained)")
    print(f"     RMSE = ${best['RMSE']:.4f}k average prediction error")

    return final_results, best_name


# ─────────────────────────────────────────────
# BEST MODEL VISUALISATION
# ─────────────────────────────────────────────

def plot_best_model(Y_test, final_results, best_name):
    """Actual vs Predicted scatter for best model. Matches notebook Section 9."""
    best_pred = final_results[best_name]["y_pred"]
    r2        = final_results[best_name]["R2"]

    lo, hi = float(Y_test.min()), float(Y_test.max())
    plt.figure(figsize=(8, 6))
    plt.scatter(Y_test, best_pred, alpha=0.6, color="steelblue",
                edgecolors="white", linewidth=0.4, s=50, label="Predictions")
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1.8, label="Perfect Fit")
    plt.title(f"Actual vs Predicted — {best_name}", fontsize=12, fontweight="bold")
    plt.xlabel("Actual House Price ($1000s)")
    plt.ylabel("Predicted House Price ($1000s)")
    plt.text(lo + 0.5, hi - 3, f"R² = {r2:.3f}", fontsize=11, color="steelblue")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"boston_{best_name}_actual_vs_pred.png", dpi=150, bbox_inches="tight")
    print(f"[Plot] Saved → boston_{best_name}_actual_vs_pred.png")
    plt.show()


# ─────────────────────────────────────────────
# FEATURE IMPORTANCE
# ─────────────────────────────────────────────

def plot_feature_importance(X_train, Y_train, feature_names):
    """Random Forest feature importances. Matches notebook Section 10."""
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, Y_train)

    importances = rf.feature_importances_
    sorted_idx  = np.argsort(importances)

    colours = ["#ED7D31" if i >= len(importances) - 3 else "#B0BEC5"
               for i in range(len(importances))]

    plt.figure(figsize=(9, 6))
    plt.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color=[colours[i] for i in sorted_idx]
    )
    plt.axvline(importances.mean(), color="gray", linestyle="--",
                linewidth=0.9, label="Mean importance")
    plt.title("Feature Importance (Random Forest)", fontsize=12, fontweight="bold")
    plt.xlabel("Importance Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("boston_feature_importance.png", dpi=150, bbox_inches="tight")
    print("[Plot] Saved → boston_feature_importance.png")

    print("\nTop 3 most important features:")
    top3 = np.argsort(importances)[::-1][:3]
    for rank, idx in enumerate(top3, 1):
        print(f"  {rank}. {feature_names[idx]} — {importances[idx]:.4f}")
    plt.show()


# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────

def print_summary_table(final_results):
    """Clean summary table sorted by R². Matches notebook Section 11."""
    summary_df = pd.DataFrame({
        name: {
            "R² Score":     round(v["R2"],   4),
            "RMSE ($000s)": round(v["RMSE"], 4),
            "MAE ($000s)":  round(v["MAE"],  4),
        }
        for name, v in final_results.items()
    }).T.sort_values("R² Score", ascending=False)

    summary_df.index.name = "Model"
    print(f"\n{'─'*55}")
    print("  FINAL SUMMARY TABLE")
    print(f"{'─'*55}")
    print(summary_df.to_string())


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def run(csv_path: str = None):
    """
    Parameters
    ----------
    csv_path : path to CSV with 13 feature cols + 'MEDV' target.
               If None, loads automatically from OpenML.

    Usage
    -----
    python boston_housing/boston_pipeline.py
    python boston_housing/boston_pipeline.py housing.csv
    """
    print("=" * 55)
    print("  Boston Housing Price Prediction Pipeline")
    print("=" * 55)

    # ── Load data ──────────────────────────────
    if csv_path:
        df = pd.read_csv(csv_path)
        target_col = "MEDV" if "MEDV" in df.columns else df.columns[-1]
        boston = df.copy()
        if target_col != "MEDV":
            boston = boston.rename(columns={target_col: "MEDV"})
        print(f"[Load] {len(boston):,} rows from '{csv_path}'")
    else:
        try:
            from sklearn.datasets import fetch_openml
            data   = fetch_openml(name="boston", version=1, as_frame=True)
            boston = data.frame.copy()
            boston.columns = list(data.feature_names) + ["MEDV"]
            print(f"[Load] {len(boston):,} rows via OpenML (Boston dataset)")
        except Exception as e:
            print(f"[Error] Could not load dataset: {e}")
            print("  → Pass a CSV path: run('housing.csv')")
            return

    print(f"  Shape   : {boston.shape}")
    print(f"  Missing : {boston.isnull().sum().sum()} values")

    feature_names = [c for c in boston.columns if c != "MEDV"]

    # ── EDA ────────────────────────────────────
    plot_target_distribution(boston)
    plot_correlation_heatmap(boston)
    plot_key_features(boston)

    # ── Baseline models ────────────────────────
    run_baseline_models(boston)

    # ── Prepare full feature matrix ────────────
    X = boston[feature_names].values
    Y = boston["MEDV"].values

    # MinMaxScaler applied inside each pipeline (same as notebook)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42
    )
    print(f"\n[Split] Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    # ── 20-Fold CV comparison ──────────────────
    run_kfold_comparison(X_train, Y_train, folds=20)

    # ── Final test-set evaluation ──────────────
    final_results, best_name = evaluate_all_models(X_train, X_test, Y_train, Y_test)

    # ── Best model visualisation ───────────────
    plot_best_model(Y_test, final_results, best_name)

    # ── Feature importance ─────────────────────
    plot_feature_importance(X_train, Y_train, feature_names)

    # ── Summary table ──────────────────────────
    print_summary_table(final_results)

    return final_results


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else None
    run(csv)
