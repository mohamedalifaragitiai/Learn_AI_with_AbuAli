"""
Model Evaluation — The Most Important Skill
=============================================
A model is only as good as your evaluation. Learn to measure right.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import (
    train_test_split, cross_val_score,
    StratifiedKFold, GridSearchCV
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

# ============================================================================
# 1. SETUP: IMBALANCED CLASSIFICATION
# ============================================================================

# Create imbalanced dataset (real-world scenario: fraud detection, churn, etc.)
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    weights=[0.9, 0.1],  # 90% class 0, 10% class 1
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Class distribution — Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")

# ============================================================================
# 2. WHY ACCURACY IS NOT ENOUGH
# ============================================================================

print("\n" + "=" * 60)
print("WHY ACCURACY LIES ON IMBALANCED DATA")
print("=" * 60)


class AlwaysPredictMajority:
    """A 'model' that always predicts the majority class."""
    def fit(self, X, y):
        self.majority = np.bincount(y).argmax()
        return self
    def predict(self, X):
        return np.full(len(X), self.majority)


dummy = AlwaysPredictMajority().fit(X_train, y_train)
y_pred_dummy = dummy.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print(f"\nDummy (always predict majority):")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_dummy):.4f}  ← Looks good!")
print(f"  F1 Score: {f1_score(y_test, y_pred_dummy):.4f}      ← Reveals the truth")
print(f"  Recall:   {recall_score(y_test, y_pred_dummy):.4f}      ← Catches 0% of positives!")

print(f"\nRandom Forest:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"  F1 Score: {f1_score(y_test, y_pred_rf):.4f}")
print(f"  Recall:   {recall_score(y_test, y_pred_rf):.4f}")

# ============================================================================
# 3. COMPLETE METRICS TOOLKIT
# ============================================================================

print("\n" + "=" * 60)
print("COMPREHENSIVE EVALUATION")
print("=" * 60)


def evaluate_model(y_true, y_pred, y_prob=None, model_name="Model"):
    """Complete evaluation of a classification model."""
    print(f"\n--- {model_name} ---")

    # Core metrics
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_true, y_pred):.4f}")

    if y_prob is not None:
        print(f"AUC-ROC:   {roc_auc_score(y_true, y_prob):.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn}  FP={fp}")
    print(f"  FN={fn}  TP={tp}")

    # Business interpretation
    print(f"\n  → False Positives (Type I):  {fp} cases flagged incorrectly")
    print(f"  → False Negatives (Type II): {fn} cases missed entirely")


y_prob_rf = rf.predict_proba(X_test)[:, 1]
evaluate_model(y_test, y_pred_rf, y_prob_rf, "Random Forest")

# ============================================================================
# 4. THRESHOLD TUNING
# ============================================================================

print("\n" + "=" * 60)
print("THRESHOLD TUNING")
print("=" * 60)
print("Default threshold is 0.5, but you can adjust based on business needs.\n")

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_pred_t = (y_prob_rf >= threshold).astype(int)
    prec = precision_score(y_test, y_pred_t, zero_division=0)
    rec = recall_score(y_test, y_pred_t)
    f1 = f1_score(y_test, y_pred_t, zero_division=0)
    print(f"  Threshold={threshold:.1f}: Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f}")

print("\n  → Lower threshold = catch more positives (higher recall, lower precision)")
print("  → Higher threshold = fewer false alarms (higher precision, lower recall)")

# ============================================================================
# 5. CROSS-VALIDATION (More reliable than single split)
# ============================================================================

print("\n" + "=" * 60)
print("CROSS-VALIDATION")
print("=" * 60)

# Stratified K-Fold preserves class balance in each fold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest (50)": RandomForestClassifier(n_estimators=50, random_state=42),
    "Random Forest (200)": RandomForestClassifier(n_estimators=200, random_state=42),
}

for name, model in models.items():
    # Use F1 as scoring metric (better for imbalanced data)
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1")
    print(f"  {name:>25}: F1 = {scores.mean():.3f} ± {scores.std():.3f}")

# ============================================================================
# 6. HYPERPARAMETER TUNING WITH GRID SEARCH
# ============================================================================

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING (GridSearchCV)")
print("=" * 60)

param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [3, 5, 10],
    "min_samples_split": [2, 5],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=0
)
grid_search.fit(X_train, y_train)

print(f"\nBest parameters: {grid_search.best_params_}")
print(f"Best CV F1: {grid_search.best_score_:.4f}")

# Evaluate best model on test set
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
print(f"Test F1: {f1_score(y_test, y_pred_best):.4f}")

# ============================================================================
# 7. DECISION FRAMEWORK
# ============================================================================

print("\n" + "=" * 60)
print("WHICH METRIC TO USE?")
print("=" * 60)
print("""
| Scenario                  | Primary Metric | Why                          |
|---------------------------|----------------|------------------------------|
| Balanced classes          | Accuracy       | Simple and meaningful        |
| Imbalanced classes        | F1 Score       | Balances precision & recall  |
| Cost of missing positive  | Recall         | Medical diagnosis, fraud     |
| Cost of false alarm       | Precision      | Spam filter, recommendations |
| Need ranking/probability  | AUC-ROC        | Threshold-independent        |
| Business KPI matters      | Custom metric  | Revenue, cost savings, etc.  |
""")


# ---
# Written by Mohamed Ali (AbuAli)
