# Project 02: Customer Churn Classifier

## Problem Statement

Build a classification model that predicts which customers will churn (cancel their subscription). This is a real business problem worth millions — and it's imbalanced, which makes it more realistic than textbook examples.

## Architecture

```mermaid
graph LR
    A[Customer Data] --> B[EDA]
    B --> C[Handle Imbalance]
    C --> D[Feature Engineering]
    D --> E[Model Training]
    E --> F[Threshold Tuning]
    F --> G[Business Impact Analysis]
```

## Learning Objectives

1. Handle imbalanced classification (churn rate ~15%)
2. Choose metrics beyond accuracy (F1, recall, precision)
3. Tune classification thresholds for business impact
4. Estimate business value of the model

## Evaluation Criteria

- F1 Score > 0.65 on minority class
- Recall > 0.70 (catching churners is critical)
- Include business impact estimation ($ saved per detected churn)

## Improvements to Try

1. Try SMOTE for oversampling
2. Use class_weight='balanced' in models
3. Build a cost-sensitive evaluation
4. Create a customer risk scoring system


---

*Written by **Mohamed Ali (AbuAli)***
