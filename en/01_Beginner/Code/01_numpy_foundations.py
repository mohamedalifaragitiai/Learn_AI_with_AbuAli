"""
NumPy Foundations for Machine Learning
=======================================
Core array operations, broadcasting, and vectorized computation.
These patterns appear in every ML codebase.
"""

import numpy as np

# ============================================================================
# 1. ARRAY CREATION
# ============================================================================

# From Python lists
data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

# Common initialization patterns in ML
zeros = np.zeros((3, 4))          # 3x4 matrix of zeros (weight init)
ones = np.ones((2, 3))            # 2x3 matrix of ones
identity = np.eye(3)              # 3x3 identity matrix
random_normal = np.random.randn(3, 4)  # Standard normal (weight init)
random_uniform = np.random.rand(3, 4)  # Uniform [0, 1)

print("Shape of matrix:", matrix.shape)  # (3, 3)
print("Data type:", matrix.dtype)         # int64
print("Number of dimensions:", matrix.ndim)  # 2

# ============================================================================
# 2. INDEXING AND SLICING
# ============================================================================

# These patterns are used constantly for data manipulation
X = np.random.randn(100, 5)  # 100 samples, 5 features

# Select specific rows/columns
first_10_samples = X[:10]           # First 10 rows
feature_0 = X[:, 0]                 # First feature (all rows)
subset = X[:10, :3]                 # First 10 samples, first 3 features

# Boolean indexing (filtering) — very common in data preprocessing
values = np.array([1, -2, 3, -4, 5, -6])
positive_only = values[values > 0]   # array([1, 3, 5])
print("Positive values:", positive_only)

# Fancy indexing
indices = np.array([0, 3, 7])
selected = X[indices]  # Select rows 0, 3, 7

# ============================================================================
# 3. VECTORIZED OPERATIONS (Why NumPy is fast)
# ============================================================================

a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])

# Element-wise operations (no loops needed!)
addition = a + b          # [5, 7, 9]
multiplication = a * b    # [4, 10, 18]
power = a ** 2            # [1, 4, 9]

# Dot product — fundamental to linear algebra and ML
dot_product = np.dot(a, b)  # 1*4 + 2*5 + 3*6 = 32

# Matrix multiplication
W = np.random.randn(5, 3)  # Weight matrix
X_batch = np.random.randn(10, 5)  # 10 samples, 5 features
output = X_batch @ W  # Matrix multiply: (10, 5) @ (5, 3) = (10, 3)
print("Output shape:", output.shape)

# ============================================================================
# 4. BROADCASTING
# ============================================================================

# NumPy automatically aligns shapes for operations
matrix = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]])

row_vector = np.array([10, 20, 30])

# This adds [10, 20, 30] to EACH row
result = matrix + row_vector
print("Broadcast result:\n", result)

# Common ML use case: subtract mean from each feature
X = np.random.randn(100, 5)
feature_means = X.mean(axis=0)     # Mean of each column (5,)
X_centered = X - feature_means     # Broadcasting: (100, 5) - (5,)

# ============================================================================
# 5. AGGREGATION FUNCTIONS
# ============================================================================

data = np.random.randn(100, 4)

# Along all elements
print("Global mean:", data.mean())
print("Global std:", data.std())

# Along specific axis
print("Column means:", data.mean(axis=0))   # Mean of each feature
print("Row sums:", data.sum(axis=1)[:5])     # Sum across features per sample

# Useful for ML
print("Min value:", data.min())
print("Max value:", data.max())
print("Argmax (index of max):", data.argmax())  # Used for classification

# ============================================================================
# 6. RESHAPING
# ============================================================================

# Reshape is critical for preparing data for ML models
flat = np.arange(12)
reshaped = flat.reshape(3, 4)    # 3 rows, 4 columns
reshaped_auto = flat.reshape(3, -1)  # -1 means "figure it out"

# Common pattern: flatten a 2D feature into 1D
image = np.random.rand(28, 28)   # 28x28 image
flattened = image.reshape(-1)     # 784-element vector
print("Flattened shape:", flattened.shape)

# Add a dimension (batch dimension)
single_sample = np.array([1.0, 2.0, 3.0])          # Shape: (3,)
batched = single_sample[np.newaxis, :]               # Shape: (1, 3)
# or equivalently:
batched = single_sample.reshape(1, -1)               # Shape: (1, 3)

# ============================================================================
# 7. PRACTICAL ML EXAMPLES
# ============================================================================


def euclidean_distance(a, b):
    """Compute Euclidean distance between two vectors."""
    return np.sqrt(np.sum((a - b) ** 2))


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors.
    Used in: recommendation systems, NLP, RAG retrieval.
    """
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def softmax(x):
    """Softmax function — converts raw scores to probabilities.
    Used in: neural network output layers, attention mechanisms.
    """
    exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
    return exp_x / exp_x.sum()


def normalize_features(X):
    """Min-max normalization to [0, 1] range.
    Used in: preprocessing for KNN, neural networks.
    """
    min_vals = X.min(axis=0)
    max_vals = X.max(axis=0)
    return (X - min_vals) / (max_vals - min_vals + 1e-8)


# Demo
v1 = np.array([1.0, 2.0, 3.0])
v2 = np.array([4.0, 5.0, 6.0])

print(f"\nEuclidean distance: {euclidean_distance(v1, v2):.4f}")
print(f"Cosine similarity: {cosine_similarity(v1, v2):.4f}")
print(f"Softmax of [2, 1, 0.1]: {softmax(np.array([2.0, 1.0, 0.1]))}")

# Feature normalization
X_raw = np.array([[100, 0.5], [200, 0.8], [150, 0.3]])
X_norm = normalize_features(X_raw)
print(f"\nNormalized features:\n{X_norm}")

print("\n--- NumPy Foundations Complete ---")


# ---
# Written by Mohamed Ali (AbuAli)
