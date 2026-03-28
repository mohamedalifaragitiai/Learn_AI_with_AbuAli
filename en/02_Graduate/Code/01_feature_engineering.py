"""
Level 02 — Feature Engineering with Sklearn Pipelines
=====================================================

Production-grade feature engineering using scikit-learn's Pipeline and
ColumnTransformer. This module demonstrates how to build reusable,
leak-proof preprocessing pipelines for mixed-type tabular data.

Topics covered:
    - ColumnTransformer for heterogeneous data
    - Custom transformers
    - Pipeline composition
    - Feature selection inside pipelines
    - Saving and loading pipelines
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
import joblib


# ---------------------------------------------------------------------------
# 1. Sample Data — simulate a credit-risk-like dataset
# ---------------------------------------------------------------------------

def create_sample_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic tabular dataset with mixed column types."""
    rng = np.random.RandomState(random_state)

    data = pd.DataFrame({
        "age": rng.randint(18, 70, size=n_samples),
        "income": rng.lognormal(mean=10.5, sigma=0.8, size=n_samples).round(2),
        "debt_ratio": rng.uniform(0, 1, size=n_samples).round(3),
        "num_open_accounts": rng.poisson(lam=5, size=n_samples),
        "employment_length": rng.choice(
            [np.nan, 1, 2, 3, 5, 7, 10, 15, 20], size=n_samples
        ),
        "home_ownership": rng.choice(
            ["RENT", "OWN", "MORTGAGE", "OTHER"], size=n_samples
        ),
        "loan_purpose": rng.choice(
            ["debt_consolidation", "credit_card", "home_improvement",
             "major_purchase", "medical", "other"],
            size=n_samples,
        ),
        "education": rng.choice(
            ["high_school", "bachelors", "masters", "phd"], size=n_samples
        ),
    })

    # Target: default (binary)
    log_odds = (
        -3
        + 0.02 * data["age"]
        - 0.3 * np.log1p(data["income"])
        + 2.0 * data["debt_ratio"]
        + 0.1 * data["num_open_accounts"]
    )
    prob = 1 / (1 + np.exp(-log_odds))
    data["default"] = rng.binomial(1, prob)

    return data


# ---------------------------------------------------------------------------
# 2. Custom Transformer — creating domain features
# ---------------------------------------------------------------------------

class FinancialFeatureCreator(BaseEstimator, TransformerMixin):
    """
    Custom transformer that creates domain-specific features.

    This is where your domain knowledge shines. Wrapping feature creation
    inside a transformer ensures it runs consistently in train and inference,
    and prevents data leakage.
    """

    def fit(self, X: pd.DataFrame, y=None):
        # Nothing to learn from training data for these features
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # Debt-to-income ratio
        X["debt_to_income"] = X["debt_ratio"] * X["income"]
        # Accounts per year of employment (handle NaN gracefully)
        X["accounts_per_year"] = X["num_open_accounts"] / X["employment_length"].replace(0, np.nan)
        # Age bins (ordinal feature)
        X["age_group"] = pd.cut(
            X["age"],
            bins=[0, 25, 35, 50, 100],
            labels=["young", "early_career", "mid_career", "senior"],
        )
        return X


# ---------------------------------------------------------------------------
# 3. Building the Pipeline
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """
    Build a complete preprocessing + model pipeline.

    Architecture:
        1. Custom feature creation (domain knowledge)
        2. ColumnTransformer for parallel preprocessing of different types
        3. Feature selection (optional but recommended)
        4. Final estimator
    """

    # Define column groups
    numeric_features = [
        "age", "income", "debt_ratio", "num_open_accounts",
        "employment_length", "debt_to_income", "accounts_per_year",
    ]
    categorical_nominal = ["home_ownership", "loan_purpose"]
    categorical_ordinal = ["education", "age_group"]

    # --- Numeric sub-pipeline ---
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # --- Categorical sub-pipelines ---
    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(
            categories=[
                ["high_school", "bachelors", "masters", "phd"],
                ["young", "early_career", "mid_career", "senior"],
            ],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    # --- Combine with ColumnTransformer ---
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("nom", nominal_pipeline, categorical_nominal),
            ("ord", ordinal_pipeline, categorical_ordinal),
        ],
        remainder="drop",  # drop any columns not explicitly handled
    )

    # --- Full pipeline ---
    pipeline = Pipeline([
        ("feature_creator", FinancialFeatureCreator()),
        ("preprocessor", preprocessor),
        ("feature_selection", SelectFromModel(
            RandomForestClassifier(n_estimators=50, random_state=42),
            threshold="median",
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced",
        )),
    ])

    return pipeline


# ---------------------------------------------------------------------------
# 4. Training and Evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate():
    """Train the pipeline and evaluate with cross-validation."""
    print("=" * 60)
    print("Production Feature Engineering Pipeline")
    print("=" * 60)

    # Create data
    df = create_sample_data(n_samples=2000)
    X = df.drop(columns=["default"])
    y = df["default"]

    print(f"\nDataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts(normalize=True).to_string()}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build and train pipeline
    pipeline = build_pipeline()

    # Cross-validation on training set
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=5, scoring="roc_auc"
    )
    print(f"\nCross-validation ROC-AUC: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    # Fit on full training set and evaluate on test
    pipeline.fit(X_train, y_train)
    test_score = pipeline.score(X_test, y_test)
    print(f"Test accuracy: {test_score:.4f}")

    return pipeline


# ---------------------------------------------------------------------------
# 5. Saving and Loading Pipelines
# ---------------------------------------------------------------------------

def save_pipeline(pipeline: Pipeline, path: str = "pipeline.joblib"):
    """
    Save the entire fitted pipeline to disk.

    The pipeline includes ALL preprocessing steps, so at inference time
    you only need the raw data — no separate preprocessing code.
    """
    joblib.dump(pipeline, path)
    print(f"\nPipeline saved to {path}")


def load_and_predict(path: str = "pipeline.joblib"):
    """Load a saved pipeline and make predictions on new data."""
    pipeline = joblib.load(path)

    # Simulate new incoming data (single row)
    new_data = pd.DataFrame([{
        "age": 35,
        "income": 55000.00,
        "debt_ratio": 0.35,
        "num_open_accounts": 4,
        "employment_length": 7,
        "home_ownership": "MORTGAGE",
        "loan_purpose": "debt_consolidation",
        "education": "bachelors",
    }])

    prediction = pipeline.predict(new_data)
    probability = pipeline.predict_proba(new_data)[:, 1]

    print(f"\nPrediction for new customer: {'DEFAULT' if prediction[0] else 'NO DEFAULT'}")
    print(f"Default probability: {probability[0]:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pipeline = train_and_evaluate()
    save_pipeline(pipeline)
    load_and_predict()


# ---
# Written by Mohamed Ali (AbuAli)
