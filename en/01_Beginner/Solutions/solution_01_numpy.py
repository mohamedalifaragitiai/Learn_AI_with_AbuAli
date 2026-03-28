"""
Solutions for Exercise 01: NumPy Operations
"""

import numpy as np


def exercise_1_create_array():
    return np.eye(5)


def exercise_2_statistics(arr):
    return {
        'mean': np.mean(arr),
        'median': np.median(arr),
        'std': np.std(arr),
        'min': np.min(arr),
        'max': np.max(arr),
    }


def exercise_3_normalize(arr):
    return (arr - arr.min()) / (arr.max() - arr.min())


def exercise_4_euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def exercise_5_matrix_operations(A, B):
    result = A @ B
    return result.sum(axis=1)


# ---
# Written by Mohamed Ali (AbuAli)
