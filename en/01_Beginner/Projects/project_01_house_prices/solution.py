"""
Project 01: House Price Predictor
===================================
Complete end-to-end regression project.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ============================================================================
# STEP 1: Generate Synthetic Dataset
# ============================================================================

def generate_house_data(n_samples=1000, random_state=42):
    """Generate realistic house price data."""
    rng = np.random.RandomState(random_state)

    sqft = rng.normal(1800, 500, n_samples).clip(600, 5000)
    bedrooms = rng.choice([1, 2, 3, 4, 5], n_samples, p=[0.05, 0.15, 0.40, 0.30, 0.10])
    bathrooms = rng.choice([1, 1.5, 2, 2.5, 3], n_samples, p=[0.10, 0.20, 0.35, 0.25, 0.10])
    age = rng.exponential(15, n_samples).clip(0, 80).astype(int)
    location_score = rng.uniform(1, 10, n_samples)
    garage = rng.choice([0, 1, 2], n_samples, p=[0.20, 0.50, 0.30])
    has_pool = rng.choice([0, 1], n_samples, p=[0.75, 0.25])

    # Price formula with realistic weights + noise
    price = (
        sqft * 150
        + bedrooms * 15000
        + bathrooms * 20000
        - age * 1500
        + location_score * 25000
        + garage * 20000
        + has_pool * 30000
        + rng.normal(0, 20000, n_samples)  # noise
    )
    price = price.clip(50000, None)

    df = pd.DataFrame({
        "sqft": sqft.round(0),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "location_score": location_score.round(1),
        "garage": garage,
        "has_pool": has_pool,
        "price": price.round(-2),
    })

    # Inject some missing values (realistic)
    mask = rng.random(n_samples) < 0.05
    df.loc[mask, "location_score"] = np.nan

    return df


# ============================================================================
# STEP 2: Exploratory Data Analysis
# ============================================================================

def explore_data(df):
    """Quick EDA — always do this before modeling."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print(f"\nShape: {df.shape}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe().round(1)}")
    print(f"\nCorrelation with price:")
    corr = df.corr(numeric_only=True)["price"].drop("price").sort_values(ascending=False)
    for feat, val in corr.items():
        bar = "█" * int(abs(val) * 20)
        sign = "+" if val > 0 else "-"
        print(f"  {feat:>16}: {sign}{abs(val):.3f} {bar}")


# ============================================================================
# STEP 3: Data Preprocessing
# ============================================================================

def preprocess(df, target_col="price"):
    """Clean and prepare data for modeling."""
    df = df.copy()

    # Handle missing values
    df["location_score"] = df["location_score"].fillna(df["location_score"].median())

    # Feature engineering
    df["sqft_per_bedroom"] = df["sqft"] / df["bedrooms"].clip(1)
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
    df["age_sqft_interaction"] = df["age"] * df["sqft"]

    # Split features and target
    y = df[target_col].values
    X = df.drop(columns=[target_col])

    return X, y


# ============================================================================
# STEP 4: Model Training & Comparison
# ============================================================================

def train_and_compare(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance."""
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=1)": Ridge(alpha=1.0),
        "Lasso (alpha=100)": Lasso(alpha=100.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        ),
    }

    results = []
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for name, model in models.items():
        # Use scaled data for linear models, raw for tree-based
        use_scaled = name in ["Linear Regression", "Ridge (alpha=1)", "Lasso (alpha=100)"]
        Xtr = X_train_scaled if use_scaled else X_train
        Xte = X_test_scaled if use_scaled else X_test

        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append({"Model": name, "RMSE": rmse, "MAE": mae, "R²": r2})
        print(f"\n  {name}:")
        print(f"    RMSE: ${rmse:,.0f}")
        print(f"    MAE:  ${mae:,.0f}")
        print(f"    R²:   {r2:.4f}")

    return models, results


# ============================================================================
# STEP 5: Feature Importance
# ============================================================================

def analyze_features(model, feature_names):
    """Show what drives the model's predictions."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        return

    sorted_idx = np.argsort(importances)[::-1]

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)
    for i in sorted_idx:
        bar = "█" * int(importances[i] / importances.max() * 30)
        print(f"  {feature_names[i]:>25}: {importances[i]:.4f} {bar}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Generate data
    df = generate_house_data(n_samples=1000)

    # EDA
    explore_data(df)

    # Preprocess
    X, y = preprocess(df)
    feature_names = X.columns.tolist()
    X = X.values

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train and compare
    models, results = train_and_compare(X_train, X_test, y_train, y_test)

    # Feature importance (using Random Forest)
    analyze_features(models["Random Forest"], feature_names)

    # Cross-validation on best model
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION (Gradient Boosting)")
    print("=" * 60)
    gb = GradientBoostingRegressor(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
    )
    cv_scores = cross_val_score(gb, X, y, cv=5, scoring="r2")
    print(f"  R² scores: {cv_scores.round(4)}")
    print(f"  Mean R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print("\n✓ Project complete!")


# ---
# Written by Mohamed Ali (AbuAli)
