# ML Pipelines Portfolio

**Author:** Oluwatobi-abu  
**Stack:** Python · scikit-learn · pandas · matplotlib · seaborn

A collection of clean, modular, sklearn-compatible machine learning pipelines built for portfolio and academic use.

---

## Projects

| Folder | Type | Task | Models |
|---|---|---|---|
| `fifa21/` | Data Cleaning | Preprocessing only | N/A |
| `spam_detection/` | NLP | Binary Classification | Naive Bayes, Logistic Regression, SVM |
| `titanic/` | Tabular | Binary Classification | Logistic Regression, Random Forest, Gradient Boosting |
| `boston_housing/` | Tabular | Regression | Linear, Ridge, Lasso, Random Forest, Gradient Boosting |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

### FIFA 21 Data Cleaning
```bash
python fifa21/fifa21_pipeline.py fifa21_raw.csv
```
Outputs: `fifa21_cleaned.csv`, two visualisation PNGs.

### Spam Detection
```bash
# Auto-select best model
python spam_detection/spam_pipeline.py spam.csv

# Specify a model
python spam_detection/spam_pipeline.py spam.csv logistic_regression
```
Models: `naive_bayes` | `logistic_regression` | `svm` | `auto`

### Titanic Survival Prediction
```bash
# Train only
python titanic/titanic_pipeline.py train.csv

# Train + generate Kaggle submission
python titanic/titanic_pipeline.py train.csv test.csv random_forest
```
Models: `logistic_regression` | `random_forest` | `gradient_boosting` | `auto`

### Boston Housing Price Prediction
```bash
# Load from OpenML automatically
python boston_housing/boston_pipeline.py

# From local CSV
python boston_housing/boston_pipeline.py housing.csv gradient_boosting
```
Models: `linear_regression` | `ridge` | `lasso` | `random_forest` | `gradient_boosting` | `auto`

---

## Pipeline Architecture

Every pipeline follows the same pattern:

```
Raw Data
   ↓
Custom Feature Engineering (TransformerMixin)
   ↓
Preprocessing (Imputation → Encoding → Scaling)
   ↓
Model Training
   ↓
Evaluation + Visualisations
```

All transformers are `fit`/`transform` compatible and can be serialised with `joblib`.

---

## Saving a Trained Pipeline

```python
import joblib
from titanic.titanic_pipeline import run

pipeline = run("train.csv")
joblib.dump(pipeline, "titanic_model.pkl")

# Later...
pipeline = joblib.load("titanic_model.pkl")
preds = pipeline.predict(new_data)
```
