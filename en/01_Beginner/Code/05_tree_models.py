"""
Tree-Based Models: Decision Trees & Random Forest
====================================================
The most practical models for tabular data.
"""

import numpy as np
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ============================================================================
# 1. DECISION TREES
# ============================================================================

print("=" * 60)
print("DECISION TREES")
print("=" * 60)

# Load the classic Iris dataset
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names
target_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train a decision tree
dt = DecisionTreeClassifier(
    max_depth=3,           # Limit depth to prevent overfitting
    min_samples_split=5,   # Minimum samples to split a node
    random_state=42
)
dt.fit(X_train, y_train)

y_pred = dt.predict(X_test)
print(f"\nDecision Tree Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"\nFeature Importances:")
for name, importance in zip(feature_names, dt.feature_importances_):
    print(f"  {name}: {importance:.4f}")

# ============================================================================
# 2. OVERFITTING DEMONSTRATION
# ============================================================================

print(f"\n{'=' * 60}")
print("OVERFITTING: DEEP vs SHALLOW TREES")
print("=" * 60)

X_large, y_large = make_classification(
    n_samples=500, n_features=10, n_informative=5,
    n_redundant=3, random_state=42
)
X_tr, X_te, y_tr, y_te = train_test_split(X_large, y_large, test_size=0.2, random_state=42)

for depth in [2, 5, 10, None]:
    dt_test = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt_test.fit(X_tr, y_tr)

    train_acc = accuracy_score(y_tr, dt_test.predict(X_tr))
    test_acc = accuracy_score(y_te, dt_test.predict(X_te))

    depth_str = str(depth) if depth else "Unlimited"
    status = ""
    if train_acc - test_acc > 0.1:
        status = " <-- OVERFITTING"
    print(f"  Depth={depth_str:>10}: Train={train_acc:.3f}, Test={test_acc:.3f}{status}")

# ============================================================================
# 3. RANDOM FOREST
# ============================================================================

print(f"\n{'=' * 60}")
print("RANDOM FOREST")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=100,       # Number of trees
    max_depth=5,            # Limit tree depth
    min_samples_split=5,    # Minimum samples to split
    max_features="sqrt",    # Random feature subset per split
    random_state=42,
    n_jobs=-1               # Use all CPU cores
)
rf.fit(X_tr, y_tr)

y_pred_rf = rf.predict(X_te)
print(f"\nRandom Forest Accuracy: {accuracy_score(y_te, y_pred_rf):.4f}")

# Compare single tree vs forest
dt_single = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_single.fit(X_tr, y_tr)
y_pred_dt = dt_single.predict(X_te)

print(f"\nSingle Tree (depth=5):  {accuracy_score(y_te, y_pred_dt):.4f}")
print(f"Random Forest (100 trees): {accuracy_score(y_te, y_pred_rf):.4f}")
print("→ Ensemble almost always wins!")

# ============================================================================
# 4. CROSS-VALIDATION
# ============================================================================

print(f"\n{'=' * 60}")
print("CROSS-VALIDATION COMPARISON")
print("=" * 60)

models = {
    "Decision Tree (depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
    "Decision Tree (depth=10)": DecisionTreeClassifier(max_depth=10, random_state=42),
    "Random Forest (50 trees)": RandomForestClassifier(n_estimators=50, random_state=42),
    "Random Forest (200 trees)": RandomForestClassifier(n_estimators=200, random_state=42),
}

for name, model in models.items():
    scores = cross_val_score(model, X_large, y_large, cv=5, scoring="accuracy")
    print(f"  {name:>30}: {scores.mean():.3f} ± {scores.std():.3f}")

# ============================================================================
# 5. WHEN TO USE WHAT
# ============================================================================

print(f"\n{'=' * 60}")
print("PRACTICAL GUIDE")
print("=" * 60)
print("""
Decision Tree:
  ✓ When you need interpretability (show to stakeholders)
  ✓ Small datasets
  ✗ Prone to overfitting
  ✗ Unstable (small data changes → very different tree)

Random Forest:
  ✓ Great default for ANY tabular problem
  ✓ Handles mixed features (numeric + categorical)
  ✓ Built-in feature importance
  ✓ Robust to overfitting
  ✗ Slower to train than single tree
  ✗ Less interpretable than single tree

Rule of thumb: Start with Random Forest. If you need
interpretability, try a shallow Decision Tree.
""")


# ---
# Written by Mohamed Ali (AbuAli)
