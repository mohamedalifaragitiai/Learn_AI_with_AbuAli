"""
Pandas Essentials for Machine Learning
========================================
Data loading, cleaning, exploration, and transformation.
Every ML project starts with Pandas.
"""

import numpy as np
import pandas as pd

# ============================================================================
# 1. CREATING AND LOADING DATA
# ============================================================================

# Create from dictionary (common for small datasets)
data = {
    "age": [25, 30, 35, 40, 28, 32, None, 45],
    "salary": [50000, 60000, 75000, 90000, 55000, 65000, 70000, 95000],
    "department": ["Engineering", "Marketing", "Engineering", "Management",
                   "Marketing", "Engineering", "Marketing", "Management"],
    "performance": [4.2, 3.8, 4.5, 4.0, 3.5, 4.8, 3.9, 4.1],
    "promoted": [True, False, True, True, False, True, False, True],
}
df = pd.DataFrame(data)

print("=== Dataset Overview ===")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nBasic statistics:\n{df.describe()}")

# Loading from file (most common in real projects)
# df = pd.read_csv("data.csv")
# df = pd.read_parquet("data.parquet")  # Faster for large datasets

# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

# Missing values — critical to check before modeling
print("\n=== Missing Values ===")
print(df.isnull().sum())
print(f"Total missing: {df.isnull().sum().sum()}")

# Value counts for categorical columns
print("\n=== Department Distribution ===")
print(df["department"].value_counts())

# Correlation matrix (numeric columns only)
print("\n=== Correlations ===")
print(df.select_dtypes(include=[np.number]).corr().round(2))

# ============================================================================
# 3. DATA CLEANING
# ============================================================================

# Handle missing values
df_clean = df.copy()

# Strategy 1: Fill with median (robust to outliers)
df_clean["age"] = df_clean["age"].fillna(df_clean["age"].median())

# Strategy 2: Drop rows with missing values
# df_clean = df_clean.dropna()

# Strategy 3: Fill with mode (for categorical)
# df_clean["category"] = df_clean["category"].fillna(df_clean["category"].mode()[0])

print("\n=== After Cleaning ===")
print(f"Missing values: {df_clean.isnull().sum().sum()}")

# Remove duplicates
df_clean = df_clean.drop_duplicates()

# ============================================================================
# 4. FEATURE ENGINEERING WITH PANDAS
# ============================================================================

# Create new features from existing ones
df_clean["salary_per_age"] = df_clean["salary"] / df_clean["age"]
df_clean["high_performer"] = (df_clean["performance"] >= 4.0).astype(int)

# Binning continuous variables
df_clean["age_group"] = pd.cut(
    df_clean["age"],
    bins=[0, 30, 40, 100],
    labels=["Junior", "Mid", "Senior"]
)

print("\n=== Engineered Features ===")
print(df_clean[["age", "salary_per_age", "high_performer", "age_group"]].head())

# ============================================================================
# 5. ENCODING CATEGORICAL VARIABLES
# ============================================================================

# One-hot encoding — most common for ML
df_encoded = pd.get_dummies(df_clean, columns=["department"], prefix="dept")
print("\n=== One-Hot Encoded ===")
print(df_encoded.columns.tolist())

# Label encoding — for ordinal categories
from sklearn.preprocessing import LabelEncoder  # noqa: E402

le = LabelEncoder()
df_clean["age_group_encoded"] = le.fit_transform(df_clean["age_group"])

# ============================================================================
# 6. GROUPBY AND AGGREGATION
# ============================================================================

print("\n=== Group Analysis ===")
group_stats = df_clean.groupby("department").agg(
    avg_salary=("salary", "mean"),
    avg_performance=("performance", "mean"),
    headcount=("age", "count"),
    promotion_rate=("promoted", "mean"),
).round(2)
print(group_stats)

# ============================================================================
# 7. FILTERING AND SELECTION
# ============================================================================

# Boolean filtering
high_earners = df_clean[df_clean["salary"] > 70000]
engineers = df_clean[df_clean["department"] == "Engineering"]

# Multiple conditions
senior_performers = df_clean[
    (df_clean["age"] > 30) & (df_clean["performance"] > 4.0)
]
print(f"\n=== Senior High Performers: {len(senior_performers)} found ===")

# .query() method (cleaner for complex filters)
result = df_clean.query("salary > 60000 and performance > 4.0")

# ============================================================================
# 8. PREPARING DATA FOR ML
# ============================================================================


def prepare_for_ml(df, target_col, drop_cols=None):
    """Prepare a DataFrame for ML modeling.

    Args:
        df: Input DataFrame
        target_col: Name of the target column
        drop_cols: Columns to exclude from features

    Returns:
        X (features array), y (target array), feature_names
    """
    df_processed = df.copy()

    if drop_cols:
        df_processed = df_processed.drop(columns=drop_cols)

    # Separate target
    y = df_processed[target_col].values
    X_df = df_processed.drop(columns=[target_col])

    # Encode remaining categoricals
    X_df = pd.get_dummies(X_df)

    # Fill any remaining NaN
    X_df = X_df.fillna(X_df.median(numeric_only=True))

    return X_df.values, y, X_df.columns.tolist()


# Usage
X, y, feature_names = prepare_for_ml(
    df_clean,
    target_col="promoted",
    drop_cols=["age_group", "age_group_encoded"]
)
print(f"\n=== ML-Ready Data ===")
print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Feature names: {feature_names}")

print("\n--- Pandas Essentials Complete ---")


# ---
# Written by Mohamed Ali (AbuAli)
