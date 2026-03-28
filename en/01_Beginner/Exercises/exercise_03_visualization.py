"""
Exercise 03: EDA and Visualization
=====================================
Create the specified visualizations. Run to generate plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def generate_data():
    """Generate sample dataset for visualization exercises."""
    np.random.seed(42)
    n = 300
    return pd.DataFrame({
        "age": np.random.normal(35, 10, n).clip(18, 65).astype(int),
        "income": np.random.exponential(50000, n).clip(20000, 200000),
        "spending_score": np.random.normal(50, 15, n).clip(0, 100),
        "category": np.random.choice(["A", "B", "C"], n, p=[0.5, 0.3, 0.2]),
        "purchased": np.random.choice([0, 1], n, p=[0.6, 0.4]),
    })


def exercise_1_distribution_plot(df):
    """Create a figure with 3 subplots:
    1. Histogram of 'age' with 20 bins
    2. KDE plot of 'income'
    3. Box plot of 'spending_score' grouped by 'category'

    Save as 'ex03_distributions.png'
    """
    # YOUR CODE HERE
    pass


def exercise_2_correlation_heatmap(df):
    """Create a correlation heatmap of all numeric columns.
    - Use 'coolwarm' colormap
    - Annotate with correlation values
    - Save as 'ex03_heatmap.png'
    """
    # YOUR CODE HERE
    pass


def exercise_3_scatter_with_insights(df):
    """Create a scatter plot:
    - X: age, Y: income
    - Color by 'purchased'
    - Add a title and legend
    - Save as 'ex03_scatter.png'
    """
    # YOUR CODE HERE
    pass


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    df = generate_data()
    print("Data shape:", df.shape)
    print(df.head())

    exercise_1_distribution_plot(df)
    exercise_2_correlation_heatmap(df)
    exercise_3_scatter_with_insights(df)

    print("\nCheck generated PNG files for your plots!")


# ---
# Written by Mohamed Ali (AbuAli)
