# Project 01: House Price Predictor

## Problem Statement

Build a regression model that predicts house prices based on property features. This is the classic ML problem — you'll go from raw data to a trained, evaluated model.

## Architecture

```mermaid
graph LR
    A[Raw Data] --> B[EDA & Cleaning]
    B --> C[Feature Engineering]
    C --> D[Model Training]
    D --> E[Evaluation]
    E --> F[Feature Importance Analysis]
```

## Dataset

We use a synthetic dataset (generated in-code) that mimics real estate data:
- **Features:** square footage, bedrooms, bathrooms, age, location score, garage, has_pool
- **Target:** sale price

## Learning Objectives

1. Complete ML workflow from data to evaluation
2. Handle missing values and outliers
3. Compare multiple regression models
4. Interpret feature importance
5. Avoid data leakage

## Files

| File | Description |
|------|-------------|
| `solution.py` | Complete implementation |
| `README.md` | This file |

## Evaluation Criteria

- RMSE < $30,000 on test set
- R² > 0.85
- Feature importance makes intuitive sense
- No data leakage (preprocessing fit only on train)

## Improvements to Try

1. Add polynomial features (e.g., sqft²)
2. Try regularized regression (Ridge, Lasso)
3. Experiment with feature selection
4. Build a simple prediction API


---

*Written by **Mohamed Ali (AbuAli)***
