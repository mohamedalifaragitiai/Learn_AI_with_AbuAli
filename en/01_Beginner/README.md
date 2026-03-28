# Level 01: Beginner — Foundations of AI & Machine Learning

> **Goal:** Build a rock-solid foundation in Python for data science, statistics, and your first ML models.

---

## Prerequisites

- Basic computer literacy
- Willingness to learn programming (no prior experience required)
- High school mathematics (algebra, basic probability)

## Learning Outcomes

By the end of this level, you will be able to:

1. Write clean Python code for data manipulation
2. Understand core statistics and probability concepts
3. Perform exploratory data analysis (EDA) on real datasets
4. Build, train, and evaluate basic ML models
5. Understand the ML workflow: data → features → model → evaluation
6. Visualize data and model results effectively

---

## Roadmap

```mermaid
graph LR
    A[Python Basics] --> B[NumPy & Pandas]
    B --> C[Statistics & Probability]
    C --> D[Data Visualization]
    D --> E[ML Fundamentals]
    E --> F[First Models]
    F --> G[Model Evaluation]
    G --> H[Projects]
```

---

## Curriculum

### Week 1-2: Python for Data Science
| Topic | File | Description |
|-------|------|-------------|
| Python Essentials | [Concepts/01_python_essentials.md](Concepts/01_python_essentials.md) | Variables, data types, control flow, functions |
| NumPy Foundations | [Code/01_numpy_foundations.py](Code/01_numpy_foundations.py) | Arrays, broadcasting, vectorized operations |
| Pandas Mastery | [Code/02_pandas_essentials.py](Code/02_pandas_essentials.py) | DataFrames, groupby, merging, cleaning |

### Week 3-4: Statistics & Visualization
| Topic | File | Description |
|-------|------|-------------|
| Statistics for ML | [Concepts/02_statistics_for_ml.md](Concepts/02_statistics_for_ml.md) | Distributions, hypothesis testing, correlation |
| Data Visualization | [Code/03_data_visualization.py](Code/03_data_visualization.py) | Matplotlib, Seaborn, effective chart design |

### Week 5-6: Machine Learning Foundations
| Topic | File | Description |
|-------|------|-------------|
| ML Fundamentals | [Concepts/03_ml_fundamentals.md](Concepts/03_ml_fundamentals.md) | Supervised vs unsupervised, bias-variance, overfitting |
| Linear & Logistic Regression | [Code/04_linear_models.py](Code/04_linear_models.py) | Implementation from scratch + sklearn |
| Decision Trees & Random Forest | [Code/05_tree_models.py](Code/05_tree_models.py) | Tree-based models, ensemble methods |
| Model Evaluation | [Code/06_model_evaluation.py](Code/06_model_evaluation.py) | Metrics, cross-validation, confusion matrix |

### Week 7-8: Projects
| Project | Description |
|---------|-------------|
| [House Price Predictor](Projects/project_01_house_prices/) | End-to-end regression on real estate data |
| [Customer Churn Classifier](Projects/project_02_churn_classifier/) | Binary classification with business metrics |

---

## Exercises

| Exercise | Topic | Difficulty |
|----------|-------|------------|
| [Exercise 1](Exercises/exercise_01_numpy.py) | NumPy operations | Easy |
| [Exercise 2](Exercises/exercise_02_pandas.py) | Pandas data wrangling | Easy-Medium |
| [Exercise 3](Exercises/exercise_03_visualization.py) | EDA and visualization | Medium |
| [Exercise 4](Exercises/exercise_04_ml_models.py) | Build and compare models | Medium |

---

## What You Should Know Before Moving On

- [ ] You can load, clean, and explore any CSV dataset confidently
- [ ] You understand the difference between regression and classification
- [ ] You can build a model, evaluate it, and explain why it works (or doesn't)
- [ ] You know what overfitting is and how to detect it
- [ ] You can interpret metrics like accuracy, precision, recall, F1, RMSE

## Common Mistakes at This Level

1. **Memorizing code instead of understanding concepts** — Focus on *why* each step exists
2. **Skipping EDA** — Always explore your data before modeling
3. **Using accuracy for imbalanced datasets** — Learn when to use precision/recall/F1
4. **Not splitting data properly** — Always use train/test split, never evaluate on training data
5. **Feature scaling** — Many algorithms require normalized features

## Interview Questions

1. Explain the bias-variance tradeoff. How does it relate to model complexity?
2. What is the difference between L1 and L2 regularization?
3. When would you use Random Forest vs Logistic Regression?
4. How do you handle missing values in a dataset?
5. Explain cross-validation. Why is it better than a single train/test split?
6. What is feature engineering? Give three examples.
7. How do you detect and handle outliers?
8. Explain the difference between parametric and non-parametric models.

---

**Next Level:** [02_Graduate — End-to-End ML Pipelines →](../02_Graduate/)


---

*Written by **Mohamed Ali (AbuAli)***
