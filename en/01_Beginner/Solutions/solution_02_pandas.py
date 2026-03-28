"""
Solutions for Exercise 02: Pandas Data Wrangling
"""

import numpy as np
import pandas as pd


def exercise_1_missing_values(df):
    # Fill salary with department median
    df["salary"] = df.groupby("department")["salary"].transform(
        lambda x: x.fillna(x.median())
    )
    # Fill performance with overall mean
    df["performance_score"] = df["performance_score"].fillna(
        df["performance_score"].mean()
    )
    return df


def exercise_2_department_stats(df):
    return df.groupby("department").agg(
        avg_salary=("salary", "mean"),
        max_experience=("experience_years", "max"),
        headcount=("name", "count"),
    )


def exercise_3_feature_engineering(df):
    df = df.copy()
    df["salary_per_year"] = df["salary"] / df["experience_years"]
    df["is_senior"] = df["experience_years"] >= 5
    df["performance_tier"] = df["performance_score"].apply(
        lambda x: "High" if x >= 4.0 else "Standard"
    )
    return df


def exercise_4_filter_and_sort(df):
    return (
        df[df["department"] == "Eng"]
        .sort_values("salary", ascending=False)
        [["name", "salary", "performance_score"]]
    )


# ---
# Written by Mohamed Ali (AbuAli)
