"""
Exercise 01: NumPy Operations
===============================
Complete each function. Run this file to check your answers.
"""

import numpy as np


def exercise_1_create_array():
    """Create a 5x5 identity matrix using NumPy."""
    # YOUR CODE HERE
    pass


def exercise_2_statistics(arr):
    """Return a dict with mean, median, std, min, max of the array.

    Args:
        arr: 1D numpy array

    Returns:
        dict with keys: 'mean', 'median', 'std', 'min', 'max'
    """
    # YOUR CODE HERE
    pass


def exercise_3_normalize(arr):
    """Normalize array to range [0, 1] using min-max normalization.

    Formula: (x - min) / (max - min)

    Args:
        arr: 1D numpy array

    Returns:
        Normalized numpy array
    """
    # YOUR CODE HERE
    pass


def exercise_4_euclidean_distance(a, b):
    """Compute Euclidean distance between two vectors.

    Args:
        a, b: 1D numpy arrays of same length

    Returns:
        float: Euclidean distance
    """
    # YOUR CODE HERE
    pass


def exercise_5_matrix_operations(A, B):
    """Perform matrix multiplication of A and B, then return the
    row-wise sum of the result.

    Args:
        A: numpy array of shape (m, n)
        B: numpy array of shape (n, p)

    Returns:
        1D array of shape (m,) — sum of each row after multiplication
    """
    # YOUR CODE HERE
    pass


# ============================================================================
# TESTS — Run this file to check your solutions
# ============================================================================

if __name__ == "__main__":
    passed = 0
    total = 5

    # Test 1
    try:
        result = exercise_1_create_array()
        assert result is not None, "Function returned None"
        assert result.shape == (5, 5), f"Expected (5,5), got {result.shape}"
        assert np.allclose(result, np.eye(5)), "Not an identity matrix"
        print("✓ Exercise 1 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 1 failed: {e}")

    # Test 2
    try:
        arr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        result = exercise_2_statistics(arr)
        assert result is not None, "Function returned None"
        assert abs(result['mean'] - 5.5) < 0.01
        assert abs(result['median'] - 5.5) < 0.01
        print("✓ Exercise 2 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 2 failed: {e}")

    # Test 3
    try:
        arr = np.array([10, 20, 30, 40, 50], dtype=float)
        result = exercise_3_normalize(arr)
        assert result is not None, "Function returned None"
        assert abs(result.min()) < 0.001, "Min should be ~0"
        assert abs(result.max() - 1.0) < 0.001, "Max should be ~1"
        print("✓ Exercise 3 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 3 failed: {e}")

    # Test 4
    try:
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        result = exercise_4_euclidean_distance(a, b)
        assert result is not None, "Function returned None"
        assert abs(result - np.sqrt(2)) < 0.001
        print("✓ Exercise 4 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 4 failed: {e}")

    # Test 5
    try:
        A = np.array([[1, 2], [3, 4]])
        B = np.array([[5, 6], [7, 8]])
        result = exercise_5_matrix_operations(A, B)
        assert result is not None, "Function returned None"
        expected = np.array([19 + 22, 43 + 50])
        assert np.allclose(result, expected), f"Expected {expected}, got {result}"
        print("✓ Exercise 5 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 5 failed: {e}")

    print(f"\nResults: {passed}/{total} passed")


# ---
# Written by Mohamed Ali (AbuAli)
