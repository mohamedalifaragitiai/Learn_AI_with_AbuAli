# Machine Learning Fundamentals

## What Is Machine Learning?

Machine learning is **pattern recognition from data**. Instead of writing explicit rules, you give the algorithm data and let it learn the rules.

```
Traditional Programming:  Rules + Data → Output
Machine Learning:         Data + Output → Rules (Model)
```

---

## Types of Machine Learning

### 1. Supervised Learning
- You have input-output pairs (features → labels)
- The model learns the mapping function

| Task | Output | Examples | Metrics |
|------|--------|----------|---------|
| **Regression** | Continuous number | Price prediction, temperature forecast | RMSE, MAE, R² |
| **Classification** | Category/class | Spam detection, image recognition | Accuracy, F1, AUC |

### 2. Unsupervised Learning
- You only have inputs, no labels
- The model finds hidden structure

| Task | Goal | Examples |
|------|------|----------|
| **Clustering** | Group similar items | Customer segmentation |
| **Dimensionality Reduction** | Compress features | PCA, t-SNE for visualization |

### 3. Reinforcement Learning (brief)
- Agent learns by trial and error
- Gets rewards/penalties for actions
- Used in: game AI, robotics, recommendation systems

---

## The ML Workflow

```mermaid
graph LR
    A[Collect Data] --> B[Explore & Clean]
    B --> C[Feature Engineering]
    C --> D[Split Data]
    D --> E[Train Model]
    E --> F[Evaluate]
    F --> G{Good Enough?}
    G -- No --> C
    G -- Yes --> H[Deploy]
```

### Step 1: Data Collection
- What data do you need?
- Is it labeled? How much do you have?
- Is it representative of the real-world problem?

### Step 2: Exploratory Data Analysis (EDA)
- Check distributions, missing values, outliers
- Visualize relationships between features and target
- Identify data quality issues early

### Step 3: Feature Engineering
- Transform raw data into useful model inputs
- Examples: encoding categories, creating ratios, binning

### Step 4: Train/Test Split
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```
- **Never** evaluate on training data
- Typical split: 80% train, 20% test

### Step 5: Model Training
```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```

### Step 6: Evaluation
Compare predictions against true values using appropriate metrics.

---

## The Bias-Variance Tradeoff

This is the most important concept in ML:

| | Low Bias | High Bias |
|---|---------|-----------|
| **Low Variance** | Perfect (hard to achieve) | Underfitting |
| **High Variance** | Overfitting | Worst case |

- **Bias** = how far off your model's average prediction is from the truth
- **Variance** = how much your model's predictions vary with different training data

**Underfitting:** Model is too simple, can't capture patterns
**Overfitting:** Model memorizes training data, fails on new data

### How to detect:
- Training accuracy high + test accuracy low = **overfitting**
- Both accuracies low = **underfitting**

### How to fix:
| Problem | Solutions |
|---------|-----------|
| Underfitting | More features, more complex model, less regularization |
| Overfitting | More data, simpler model, regularization, dropout |

---

## Key Algorithms (Beginner Level)

### Linear Regression
- Fits a straight line (or hyperplane) to data
- Best for: continuous targets with linear relationships
- Formula: ŷ = w₁x₁ + w₂x₂ + ... + b

### Logistic Regression
- Linear model + sigmoid function for classification
- Outputs probability between 0 and 1
- Despite the name, it's a **classifier**

### Decision Trees
- Series of if-then rules learned from data
- Easy to interpret and visualize
- Prone to overfitting

### Random Forest
- Many decision trees voting together (ensemble)
- More robust than a single tree
- Great default choice for tabular data

### K-Nearest Neighbors (KNN)
- Classify by majority vote of nearest neighbors
- Simple but slow for large datasets
- Sensitive to feature scaling

---

## Model Evaluation Metrics

### For Classification:

| Metric | Formula | When to use |
|--------|---------|-------------|
| **Accuracy** | Correct / Total | Balanced classes only |
| **Precision** | TP / (TP + FP) | When false positives are costly |
| **Recall** | TP / (TP + FN) | When false negatives are costly |
| **F1 Score** | 2 × (P × R) / (P + R) | Imbalanced classes |
| **AUC-ROC** | Area under ROC curve | Overall model comparison |

### For Regression:

| Metric | Description | When to use |
|--------|-------------|-------------|
| **MAE** | Mean absolute error | Interpretable, robust to outliers |
| **RMSE** | Root mean squared error | Penalizes large errors more |
| **R²** | Explained variance ratio | How much variance your model explains |

---

## Cross-Validation

Instead of a single train/test split, use k-fold cross-validation:

1. Split data into k folds (typically k=5)
2. Train on k-1 folds, evaluate on the remaining fold
3. Repeat k times, each fold serving as test once
4. Average the k scores

This gives a **more reliable estimate** of model performance.

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5, scoring='f1')
print(f"F1: {scores.mean():.3f} ± {scores.std():.3f}")
```


---

*Written by **Mohamed Ali (AbuAli)***
