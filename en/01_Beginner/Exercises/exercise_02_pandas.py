"""
Exercise 02: Pandas Data Wrangling
====================================
Complete each function. Run this file to check your answers.
"""

import numpy as np
import pandas as pd


def get_sample_data():
    """Returns a sample DataFrame for exercises."""
    return pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Hank"],
        "department": ["Eng", "Marketing", "Eng", "Sales", "Marketing", "Eng", "Sales", "Eng"],
        "salary": [95000, 65000, 110000, 72000, 58000, 105000, 78000, np.nan],
        "experience_years": [5, 3, 8, 4, 2, 7, 5, 6],
        "performance_score": [4.5, 3.2, 4.8, 3.9, np.nan, 4.6, 3.7, 4.1],
    })


def exercise_1_missing_values(df):
    """Fill missing salary with department median and missing performance
    with overall mean. Return the cleaned DataFrame.

    Args:
        df: DataFrame from get_sample_data()

    Returns:
        DataFrame with no missing values
    """
    # YOUR CODE HERE
    pass


def exercise_2_department_stats(df):
    """Calculate per-department statistics.

    Returns a DataFrame with columns: avg_salary, max_experience, headcount
    indexed by department.
    """
    # YOUR CODE HERE
    pass


def exercise_3_feature_engineering(df):
    """Add these columns to the DataFrame:
    - 'salary_per_year': salary / experience_years
    - 'is_senior': True if experience_years >= 5
    - 'performance_tier': 'High' if score >= 4.0, else 'Standard'

    Returns the modified DataFrame.
    """
    # YOUR CODE HERE
    pass


def exercise_4_filter_and_sort(df):
    """Return rows where department is 'Eng', sorted by salary descending.
    Only include columns: name, salary, performance_score.
    """
    # YOUR CODE HERE
    pass


# ============================================================================
# TESTS
# ============================================================================

if __name__ == "__main__":
    passed = 0
    total = 4
    df = get_sample_data()

    # Test 1
    try:
        result = exercise_1_missing_values(df.copy())
        assert result is not None, "Returned None"
        assert result.isnull().sum().sum() == 0, "Still has missing values"
        print("✓ Exercise 1 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 1 failed: {e}")

    # Test 2
    try:
        clean_df = df.copy()
        clean_df["salary"] = clean_df["salary"].fillna(clean_df["salary"].median())
        result = exercise_2_department_stats(clean_df)
        assert result is not None, "Returned None"
        assert "avg_salary" in result.columns
        assert len(result) == 3  # 3 departments
        print("✓ Exercise 2 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 2 failed: {e}")

    # Test 3
    try:
        clean_df = df.copy().dropna()
        result = exercise_3_feature_engineering(clean_df)
        assert result is not None, "Returned None"
        assert "salary_per_year" in result.columns
        assert "is_senior" in result.columns
        assert "performance_tier" in result.columns
        print("✓ Exercise 3 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 3 failed: {e}")

    # Test 4
    try:
        clean_df = df.copy().dropna()
        result = exercise_4_filter_and_sort(clean_df)
        assert result is not None, "Returned None"
        assert all(result.columns == ["name", "salary", "performance_score"])
        assert result.iloc[0]["salary"] >= result.iloc[-1]["salary"]
        print("✓ Exercise 4 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 4 failed: {e}")

    print(f"\nResults: {passed}/{total} passed")


# ---
# Written by Mohamed Ali (AbuAli)
