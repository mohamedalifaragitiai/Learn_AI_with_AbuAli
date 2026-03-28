"""
Project 02: Customer Churn Classifier
========================================
Imbalanced classification with business impact analysis.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, f1_score, recall_score,
    precision_recall_curve, roc_auc_score
)

# ============================================================================
# STEP 1: Generate Synthetic Churn Data
# ============================================================================

def generate_churn_data(n_samples=2000, churn_rate=0.15, random_state=42):
    """Generate realistic customer churn dataset."""
    rng = np.random.RandomState(random_state)

    tenure = rng.exponential(24, n_samples).clip(1, 72).astype(int)
    monthly_charges = rng.normal(65, 25, n_samples).clip(20, 120)
    total_charges = monthly_charges * tenure + rng.normal(0, 100, n_samples)
    num_products = rng.choice([1, 2, 3, 4], n_samples, p=[0.30, 0.35, 0.25, 0.10])
    support_calls = rng.poisson(1.5, n_samples).clip(0, 10)
    contract_type = rng.choice([0, 1, 2], n_samples, p=[0.45, 0.30, 0.25])
    payment_delay_days = rng.exponential(3, n_samples).clip(0, 30).astype(int)

    # Churn probability based on features
    churn_score = (
        -0.05 * tenure
        + 0.02 * monthly_charges
        + 0.3 * support_calls
        - 0.5 * num_products
        - 0.8 * contract_type
        + 0.1 * payment_delay_days
        + rng.normal(0, 1, n_samples)
    )

    # Calibrate threshold to get desired churn rate
    threshold = np.percentile(churn_score, (1 - churn_rate) * 100)
    churn = (churn_score > threshold).astype(int)

    df = pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.clip(0).round(2),
        "num_products": num_products,
        "support_calls": support_calls,
        "contract_type": contract_type,  # 0=monthly, 1=annual, 2=two_year
        "payment_delay_days": payment_delay_days,
        "churned": churn,
    })

    return df


# ============================================================================
# STEP 2: EDA
# ============================================================================

def analyze_churn(df):
    """Analyze churn patterns in the data."""
    print("=" * 60)
    print("CHURN ANALYSIS")
    print("=" * 60)

    churn_rate = df["churned"].mean()
    print(f"\nOverall churn rate: {churn_rate:.1%}")
    print(f"Churned: {df['churned'].sum()}, Retained: {(1 - df['churned']).sum()}")

    print("\n--- Average values by churn status ---")
    comparison = df.groupby("churned").mean(numeric_only=True).round(2).T
    comparison.columns = ["Retained", "Churned"]
    comparison["Diff"] = comparison["Churned"] - comparison["Retained"]
    print(comparison)


# ============================================================================
# STEP 3: Train and Evaluate
# ============================================================================

def train_models(X_train, X_test, y_train, y_test, feature_names):
    """Train multiple models with class imbalance handling."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=4, random_state=42
        ),
    }

    print("\n" + "=" * 60)
    print("MODEL RESULTS")
    print("=" * 60)

    best_model = None
    best_f1 = 0

    for name, model in models.items():
        use_scaled = "Logistic" in name
        Xtr = X_train_s if use_scaled else X_train
        Xte = X_test_s if use_scaled else X_test

        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]

        f1 = f1_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        print(f"\n  {name}:")
        print(f"    F1={f1:.3f}  Recall={recall:.3f}  AUC={auc:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = (name, model, use_scaled)

    # Detailed report for best model
    name, model, use_scaled = best_model
    Xte = X_test_s if use_scaled else X_test
    y_pred = model.predict(Xte)
    print(f"\n--- Best Model: {name} ---")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

    return models


# ============================================================================
# STEP 4: Threshold Optimization
# ============================================================================

def optimize_threshold(model, X_test, y_test):
    """Find optimal threshold that maximizes F1 on the positive class."""
    y_prob = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)

    # F1 at each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[min(best_idx, len(thresholds) - 1)]

    print("\n" + "=" * 60)
    print("THRESHOLD OPTIMIZATION")
    print("=" * 60)
    print(f"  Default threshold (0.5) F1: {f1_score(y_test, (y_prob >= 0.5).astype(int)):.3f}")
    print(f"  Optimal threshold ({best_threshold:.2f}) F1: {f1_scores[best_idx]:.3f}")

    return best_threshold


# ============================================================================
# STEP 5: Business Impact
# ============================================================================

def business_impact(y_test, y_pred, avg_customer_value=1200):
    """Estimate business value of the churn model."""
    from sklearn.metrics import confusion_matrix

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # Assumptions
    retention_cost = 50        # Cost of retention campaign per customer
    retention_success = 0.30   # 30% of flagged churners actually retained

    customers_saved = tp * retention_success
    revenue_saved = customers_saved * avg_customer_value
    campaign_cost = (tp + fp) * retention_cost
    net_value = revenue_saved - campaign_cost
    missed_revenue = fn * avg_customer_value

    print("\n" + "=" * 60)
    print("BUSINESS IMPACT ANALYSIS")
    print("=" * 60)
    print(f"  True Positives (detected churners): {tp}")
    print(f"  False Positives (false alarms):     {fp}")
    print(f"  False Negatives (missed churners):  {fn}")
    print(f"\n  Customers saved (est.): {customers_saved:.0f}")
    print(f"  Revenue saved:   ${revenue_saved:,.0f}")
    print(f"  Campaign cost:   ${campaign_cost:,.0f}")
    print(f"  Net value:       ${net_value:,.0f}")
    print(f"  Missed revenue:  ${missed_revenue:,.0f}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Generate data
    df = generate_churn_data(n_samples=2000)
    analyze_churn(df)

    # Prepare
    X = df.drop(columns=["churned"]).values
    y = df["churned"].values
    feature_names = df.drop(columns=["churned"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train
    models = train_models(X_train, X_test, y_train, y_test, feature_names)

    # Optimize threshold
    rf = models["Random Forest"]
    best_threshold = optimize_threshold(rf, X_test, y_test)

    # Business impact with optimized threshold
    y_prob = rf.predict_proba(X_test)[:, 1]
    y_pred_optimized = (y_prob >= best_threshold).astype(int)
    business_impact(y_test, y_pred_optimized)

    print("\n✓ Project complete!")


# ---
# Written by Mohamed Ali (AbuAli)
