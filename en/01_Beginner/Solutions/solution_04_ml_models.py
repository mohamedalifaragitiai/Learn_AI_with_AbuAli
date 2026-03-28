"""
Solutions for Exercise 04: Build and Compare ML Models
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# Recreate the same dataset
X, y = make_classification(
    n_samples=800, n_features=8, n_informative=5,
    n_redundant=2, weights=[0.7, 0.3], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


def exercise_1_baseline():
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, preds


def exercise_2_random_forest():
    model = RandomForestClassifier(
        n_estimators=100, max_depth=5,
        class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, preds


def exercise_3_compare_models():
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5, scoring="f1")
        results[name] = scores.mean()
    return results


def exercise_4_best_threshold(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    best_threshold = 0.5
    best_f1 = 0.0

    for t in np.arange(0.1, 0.9, 0.05):
        preds = (y_prob >= t).astype(int)
        f1 = f1_score(y_test, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = round(t, 2)

    return best_threshold, best_f1


# ---
# Written by Mohamed Ali (AbuAli)
