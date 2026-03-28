"""
Solutions for Exercise 03: EDA and Visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from exercise_03_visualization import generate_data


def exercise_1_distribution_plot(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(df["age"], bins=20, edgecolor="black", alpha=0.7)
    axes[0].set_title("Age Distribution")
    axes[0].set_xlabel("Age")

    sns.kdeplot(data=df, x="income", fill=True, ax=axes[1])
    axes[1].set_title("Income Distribution")

    sns.boxplot(data=df, x="category", y="spending_score", ax=axes[2])
    axes[2].set_title("Spending Score by Category")

    plt.tight_layout()
    plt.savefig("ex03_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()


def exercise_2_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("ex03_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()


def exercise_3_scatter_with_insights(df):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=df, x="age", y="income", hue="purchased", alpha=0.6, ax=ax)
    ax.set_title("Age vs Income (colored by Purchase)")
    ax.set_xlabel("Age")
    ax.set_ylabel("Income")
    plt.tight_layout()
    plt.savefig("ex03_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    df = generate_data()
    exercise_1_distribution_plot(df)
    exercise_2_correlation_heatmap(df)
    exercise_3_scatter_with_insights(df)
    print("All plots saved!")


# ---
# Written by Mohamed Ali (AbuAli)
