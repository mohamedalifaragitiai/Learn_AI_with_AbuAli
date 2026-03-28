# Level 02: Graduate — End-to-End ML Pipelines & Advanced Models

> **Goal:** Go beyond toy models. Build production-quality ML pipelines with rigorous feature engineering, gradient boosting, hyperparameter optimization, and experiment tracking.

---

## Prerequisites

- Level 01 complete (Python, Pandas, basic ML models, evaluation metrics)
- Comfortable with scikit-learn's fit/predict pattern
- Understand train/test splits and cross-validation
- Basic command-line skills

## Learning Outcomes

By the end of this level, you will be able to:

1. Design and implement reusable feature engineering pipelines
2. Build high-performance models with XGBoost, LightGBM, and CatBoost
3. Apply systematic hyperparameter optimization (Grid, Random, Bayesian)
4. Track experiments, metrics, and artifacts with MLflow
5. Build end-to-end data pipelines from raw data to predictions
6. Handle real-world data challenges: class imbalance, leakage, missing data at scale

---

## Roadmap

```mermaid
graph LR
    A[Feature Engineering] --> B[Advanced Preprocessing]
    B --> C[Gradient Boosting Models]
    C --> D[Hyperparameter Optimization]
    D --> E[Experiment Tracking — MLflow]
    E --> F[Data Pipelines]
    F --> G[Model Interpretation]
    G --> H[Projects]
```

---

## Curriculum

### Week 1-2: Feature Engineering & Advanced Preprocessing
| Topic | File | Description |
|-------|------|-------------|
| Feature Engineering | [Concepts/01_feature_engineering.md](Concepts/01_feature_engineering.md) | Encoding, scaling, feature creation, selection, pipelines |
| Sklearn Pipelines | [Code/01_feature_engineering.py](Code/01_feature_engineering.py) | Production feature engineering with ColumnTransformer & Pipeline |
| Advanced Preprocessing | [Code/02_advanced_preprocessing.py](Code/02_advanced_preprocessing.py) | Handling imbalanced data, target encoding, feature hashing |

### Week 3-4: Gradient Boosting & Advanced Models
| Topic | File | Description |
|-------|------|-------------|
| Boosting Concepts | [Concepts/02_gradient_boosting.md](Concepts/02_gradient_boosting.md) | Gradient boosting theory, XGBoost vs LightGBM vs CatBoost |
| XGBoost & LightGBM | [Code/03_gradient_boosting.py](Code/03_gradient_boosting.py) | Training, tuning, and interpreting boosted tree models |
| Stacking & Blending | [Code/04_ensemble_methods.py](Code/04_ensemble_methods.py) | Advanced ensembles: stacking, blending, voting |

### Week 5-6: Hyperparameter Optimization & Experiment Tracking
| Topic | File | Description |
|-------|------|-------------|
| Hyperparameter Tuning | [Concepts/03_hyperparameter_optimization.md](Concepts/03_hyperparameter_optimization.md) | Grid search, random search, Bayesian optimization (Optuna) |
| Optuna in Practice | [Code/05_hyperparameter_optimization.py](Code/05_hyperparameter_optimization.py) | Bayesian search with Optuna, pruning, multi-objective |
| Experiment Tracking | [Code/06_experiment_tracking.py](Code/06_experiment_tracking.py) | MLflow setup, logging runs, model registry |

### Week 7-8: Projects
| Project | Description |
|---------|-------------|
| [Credit Risk Scoring Pipeline](Projects/project_01_credit_risk/) | End-to-end pipeline: data cleaning, feature engineering, boosted models, MLflow tracking, threshold optimization |
| [Recommendation System](Projects/project_02_recommendation_system/) | Collaborative & content-based filtering with evaluation on real user-item data |

---

## Exercises

| Exercise | Topic | Difficulty |
|----------|-------|------------|
| [Exercise 1](Exercises/exercise_01_feature_engineering.py) | Build a feature pipeline for messy tabular data | Medium |
| [Exercise 2](Exercises/exercise_02_xgboost.py) | Train and tune XGBoost on an imbalanced dataset | Medium |
| [Exercise 3](Exercises/exercise_03_optuna.py) | Bayesian hyperparameter search with Optuna | Medium-Hard |
| [Exercise 4](Exercises/exercise_04_mlflow.py) | Track a full experiment lifecycle in MLflow | Hard |
| [Exercise 5](Exercises/exercise_05_pipeline.py) | End-to-end pipeline with automated feature selection | Hard |

---

## What You Should Know Before Moving On

- [ ] You can build a full sklearn Pipeline with ColumnTransformer for mixed data types
- [ ] You understand how gradient boosting works (not just how to call it)
- [ ] You can tune hyperparameters systematically with Optuna and explain early stopping
- [ ] You can track experiments in MLflow and compare runs meaningfully
- [ ] You know how to detect and prevent data leakage in pipelines
- [ ] You can handle class imbalance (SMOTE, class weights, threshold tuning)
- [ ] You can explain feature importance and use SHAP values for model interpretation

## Common Mistakes at This Level

1. **Data leakage in pipelines** — Fitting transformers on the full dataset before splitting. Always fit on train only.
2. **Tuning too many hyperparameters at once** — Start with the most impactful ones (learning rate, n_estimators, max_depth).
3. **Ignoring feature interactions** — Gradient boosting handles some automatically, but explicit interaction features can still help.
4. **Over-engineering features** — More features are not always better. Use feature importance and selection to prune.
5. **Not setting a random seed** — Reproducibility matters. Set seeds for train/test split, model training, and hyperparameter search.
6. **Treating MLflow as optional** — If you cannot reproduce a result, it does not count. Track everything from day one.

## Interview Questions

1. Explain how gradient boosting works. How does it differ from bagging (e.g., Random Forest)?
2. What is the difference between XGBoost, LightGBM, and CatBoost? When would you pick each?
3. How do you prevent data leakage in a feature engineering pipeline? Give a concrete example.
4. Explain target encoding. What are its advantages and risks?
5. What is Bayesian hyperparameter optimization? How does it improve over grid/random search?
6. How do you handle a dataset with 95% class 0 and 5% class 1?
7. What are SHAP values? How do they differ from built-in feature importance?
8. Explain early stopping in gradient boosting. Why is it important?
9. What is the purpose of an ML experiment tracker like MLflow? What should you log?
10. How do you decide between creating new features vs. selecting from existing ones?

---

**Previous Level:** [01_Beginner ←](../01_Beginner/) | **Next Level:** [03_Junior — APIs, Deployment & MLOps →](../03_Junior/)


---

*Written by **Mohamed Ali (AbuAli)***
