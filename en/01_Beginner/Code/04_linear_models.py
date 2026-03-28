"""
Linear Models: Regression & Classification
=============================================
From-scratch implementations + sklearn usage.
Understanding these is essential — they're the building blocks.
"""

import numpy as np
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report
)

# ============================================================================
# 1. LINEAR REGRESSION — FROM SCRATCH
# ============================================================================

print("=" * 60)
print("LINEAR REGRESSION FROM SCRATCH")
print("=" * 60)


class LinearRegressionScratch:
    """Linear regression using gradient descent.

    This teaches you what sklearn does under the hood.
    y = X @ w + b, minimize MSE using gradient descent.
    """

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Initialize weights to zeros
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for i in range(self.n_iter):
            # Forward pass: predictions
            y_pred = X @ self.weights + self.bias

            # Compute loss (MSE)
            loss = np.mean((y_pred - y) ** 2)
            self.loss_history.append(loss)

            # Compute gradients
            dw = (2 / n_samples) * (X.T @ (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)

            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

    def predict(self, X):
        return X @ self.weights + self.bias


# Generate regression data
X, y = make_regression(n_samples=200, n_features=3, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features (important for gradient descent)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train from-scratch model
model_scratch = LinearRegressionScratch(learning_rate=0.01, n_iterations=1000)
model_scratch.fit(X_train_scaled, y_train)

y_pred_scratch = model_scratch.predict(X_test_scaled)
print(f"\nFrom Scratch — RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_scratch)):.2f}")
print(f"From Scratch — R²:   {r2_score(y_test, y_pred_scratch):.4f}")
print(f"Final loss: {model_scratch.loss_history[-1]:.2f}")

# ============================================================================
# 2. LINEAR REGRESSION — SKLEARN (Production approach)
# ============================================================================

print(f"\n{'=' * 60}")
print("LINEAR REGRESSION WITH SKLEARN")
print("=" * 60)

model_sklearn = LinearRegression()
model_sklearn.fit(X_train, y_train)  # No need to scale for sklearn LR

y_pred_sklearn = model_sklearn.predict(X_test)
print(f"\nsklearn — RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_sklearn)):.2f}")
print(f"sklearn — R²:   {r2_score(y_test, y_pred_sklearn):.4f}")
print(f"Coefficients: {model_sklearn.coef_.round(2)}")
print(f"Intercept: {model_sklearn.intercept_:.2f}")

# ============================================================================
# 3. LOGISTIC REGRESSION — FROM SCRATCH
# ============================================================================

print(f"\n{'=' * 60}")
print("LOGISTIC REGRESSION FROM SCRATCH")
print("=" * 60)


def sigmoid(z):
    """Sigmoid function: maps any real number to (0, 1)."""
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegressionScratch:
    """Binary logistic regression using gradient descent.

    Uses cross-entropy loss (log loss), not MSE.
    """

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iter):
            z = X @ self.weights + self.bias
            y_pred = sigmoid(z)

            # Gradients of cross-entropy loss
            dw = (1 / n_samples) * (X.T @ (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# Generate classification data
X_cls, y_cls = make_classification(
    n_samples=300, n_features=4, n_informative=3,
    n_redundant=1, random_state=42
)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

# Scale for gradient descent
scaler_c = StandardScaler()
X_train_c_scaled = scaler_c.fit_transform(X_train_c)
X_test_c_scaled = scaler_c.transform(X_test_c)

# From scratch
lr_scratch = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000)
lr_scratch.fit(X_train_c_scaled, y_train_c)
y_pred_scratch_c = lr_scratch.predict(X_test_c_scaled)

print(f"\nFrom Scratch — Accuracy: {accuracy_score(y_test_c, y_pred_scratch_c):.4f}")

# ============================================================================
# 4. LOGISTIC REGRESSION — SKLEARN
# ============================================================================

print(f"\n{'=' * 60}")
print("LOGISTIC REGRESSION WITH SKLEARN")
print("=" * 60)

lr_sklearn = LogisticRegression(max_iter=1000, random_state=42)
lr_sklearn.fit(X_train_c, y_train_c)

y_pred_sklearn_c = lr_sklearn.predict(X_test_c)
print(f"\nsklearn — Accuracy: {accuracy_score(y_test_c, y_pred_sklearn_c):.4f}")
print(f"\nClassification Report:\n{classification_report(y_test_c, y_pred_sklearn_c)}")

# ============================================================================
# 5. KEY TAKEAWAYS
# ============================================================================

print("=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. Linear Regression minimizes MSE → continuous output
2. Logistic Regression minimizes cross-entropy → probability output
3. Both use gradient descent to find optimal weights
4. Feature scaling is critical for gradient descent convergence
5. sklearn handles all this for you — but understanding the math helps debugging
""")


# ---
# Written by Mohamed Ali (AbuAli)
