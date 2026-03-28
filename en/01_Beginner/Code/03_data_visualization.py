"""
Data Visualization for ML
===========================
Effective charts for EDA and model evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set clean style
sns.set_theme(style="whitegrid", palette="deep")

# ============================================================================
# 1. GENERATE SAMPLE DATA
# ============================================================================

np.random.seed(42)
n = 200

df = pd.DataFrame({
    "feature_1": np.random.randn(n),
    "feature_2": np.random.randn(n) * 2 + 1,
    "feature_3": np.random.exponential(2, n),
    "target": np.random.choice(["Class A", "Class B", "Class C"], n),
    "score": np.random.rand(n) * 100,
})

# ============================================================================
# 2. DISTRIBUTION PLOTS (First thing to do in EDA)
# ============================================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Histogram
axes[0].hist(df["feature_1"], bins=30, edgecolor="black", alpha=0.7)
axes[0].set_title("Histogram — Feature 1")
axes[0].set_xlabel("Value")
axes[0].set_ylabel("Count")

# KDE (smooth distribution)
sns.kdeplot(data=df, x="feature_2", fill=True, ax=axes[1])
axes[1].set_title("KDE — Feature 2")

# Box plot (outlier detection)
sns.boxplot(data=df[["feature_1", "feature_2", "feature_3"]], ax=axes[2])
axes[2].set_title("Box Plot — All Features")

plt.tight_layout()
plt.savefig("01_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 01_distributions.png")

# ============================================================================
# 3. RELATIONSHIP PLOTS
# ============================================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Scatter plot with hue
sns.scatterplot(
    data=df, x="feature_1", y="feature_2",
    hue="target", alpha=0.6, ax=axes[0]
)
axes[0].set_title("Scatter — Feature 1 vs Feature 2")

# Correlation heatmap
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, ax=axes[1])
axes[1].set_title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("02_relationships.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02_relationships.png")

# ============================================================================
# 4. CATEGORICAL PLOTS
# ============================================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Count plot
sns.countplot(data=df, x="target", ax=axes[0])
axes[0].set_title("Class Distribution")
axes[0].set_ylabel("Count")

# Violin plot (distribution per class)
sns.violinplot(data=df, x="target", y="score", ax=axes[1])
axes[1].set_title("Score Distribution by Class")

plt.tight_layout()
plt.savefig("03_categorical.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 03_categorical.png")

# ============================================================================
# 5. MODEL EVALUATION PLOTS
# ============================================================================


def plot_confusion_matrix(y_true, y_pred, labels, filename="confusion_matrix.png"):
    """Plot a confusion matrix — essential for classification evaluation."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def plot_learning_curve(train_scores, val_scores, filename="learning_curve.png"):
    """Plot learning curve — detect overfitting/underfitting."""
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(train_scores) + 1)
    ax.plot(epochs, train_scores, "b-", label="Training")
    ax.plot(epochs, val_scores, "r-", label="Validation")
    ax.set_xlabel("Epoch / Data Size")
    ax.set_ylabel("Score")
    ax.set_title("Learning Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def plot_feature_importance(feature_names, importances, filename="feature_importance.png"):
    """Plot feature importance — understand what drives the model."""
    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_names) * 0.4)))
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color="steelblue"
    )
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


# Demo: simulated learning curve
train = [0.5 + 0.04 * i for i in range(20)]
val = [0.45 + 0.03 * i - 0.001 * i**1.3 for i in range(20)]
plot_learning_curve(train, val)

# Demo: feature importance
features = ["Age", "Income", "Education", "Experience", "Location"]
importances = np.array([0.15, 0.35, 0.20, 0.25, 0.05])
plot_feature_importance(features, importances)

print("\n--- Visualization Complete ---")


# ---
# Written by Mohamed Ali (AbuAli)
