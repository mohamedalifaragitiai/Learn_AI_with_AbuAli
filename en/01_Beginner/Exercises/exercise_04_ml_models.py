"""
Exercise 04: Build and Compare ML Models
==========================================
Train, evaluate, and compare models on a classification task.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report


# Generate dataset
X, y = make_classification(
    n_samples=800, n_features=8, n_informative=5,
    n_redundant=2, weights=[0.7, 0.3], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


def exercise_1_baseline():
    """Train a LogisticRegression with default params.
    Return (model, predictions_on_test_set).
    """
    # YOUR CODE HERE
    pass


def exercise_2_random_forest():
    """Train a RandomForestClassifier with:
    - 100 estimators
    - max_depth=5
    - class_weight='balanced'

    Return (model, predictions_on_test_set).
    """
    # YOUR CODE HERE
    pass


def exercise_3_compare_models():
    """Use 5-fold cross-validation to compare:
    - LogisticRegression
    - DecisionTreeClassifier(max_depth=5)
    - RandomForestClassifier(n_estimators=100)

    Return a dict: {'model_name': mean_f1_score}
    Use scoring='f1' in cross_val_score.
    """
    # YOUR CODE HERE
    pass


def exercise_4_best_threshold(model, X_test, y_test):
    """Find the threshold that maximizes F1 score.
    Test thresholds from 0.1 to 0.9 in steps of 0.05.

    Args:
        model: Trained model with predict_proba
        X_test: Test features
        y_test: True labels

    Returns:
        tuple: (best_threshold, best_f1_score)
    """
    # YOUR CODE HERE
    pass


# ============================================================================
# TESTS
# ============================================================================

if __name__ == "__main__":
    passed = 0
    total = 4

    # Test 1
    try:
        model, preds = exercise_1_baseline()
        assert model is not None and preds is not None
        f1 = f1_score(y_test, preds)
        print(f"✓ Exercise 1 passed — Logistic Regression F1: {f1:.3f}")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 1 failed: {e}")

    # Test 2
    try:
        model, preds = exercise_2_random_forest()
        assert model is not None and preds is not None
        f1 = f1_score(y_test, preds)
        print(f"✓ Exercise 2 passed — Random Forest F1: {f1:.3f}")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 2 failed: {e}")

    # Test 3
    try:
        result = exercise_3_compare_models()
        assert result is not None
        assert len(result) == 3
        for name, score in result.items():
            print(f"  {name}: F1={score:.3f}")
        print("✓ Exercise 3 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 3 failed: {e}")

    # Test 4
    try:
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        threshold, f1 = exercise_4_best_threshold(rf, X_test, y_test)
        assert 0 < threshold < 1
        print(f"✓ Exercise 4 passed — Best threshold: {threshold:.2f}, F1: {f1:.3f}")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 4 failed: {e}")

    print(f"\nResults: {passed}/{total} passed")


# ---
# Written by Mohamed Ali (AbuAli)
