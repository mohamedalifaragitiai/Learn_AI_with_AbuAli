# Feature Engineering

> Feature engineering is the process of transforming raw data into features that better represent the underlying problem to the model, resulting in improved accuracy on unseen data.

---

## Why Feature Engineering Matters

A well-engineered feature can be worth more than a complex model. In Kaggle competitions and real-world ML systems alike, feature engineering consistently separates good models from great ones.

**Key insight:** Models learn from the features you give them. If the signal is not in the features, no algorithm can find it.

---

## Types of Feature Engineering

### 1. Numerical Transformations

| Technique | When to Use | Example |
|-----------|-------------|---------|
| **Log transform** | Right-skewed distributions (income, prices) | `np.log1p(income)` |
| **Square root** | Count data with moderate skew | `np.sqrt(num_transactions)` |
| **Binning** | When relationships are non-linear or for interpretability | Age groups: 18-25, 26-35, etc. |
| **Polynomial features** | Capturing non-linear relationships | `income^2`, `income * age` |
| **Standardization** | Features on different scales (required by many algorithms) | `(x - mean) / std` |
| **Min-Max scaling** | When you need values in [0, 1] | `(x - min) / (max - min)` |

### 2. Categorical Encoding

| Technique | When to Use | Cardinality |
|-----------|-------------|-------------|
| **One-Hot Encoding** | Nominal categories, low cardinality | < 15 categories |
| **Ordinal Encoding** | Categories with natural order | Any |
| **Target Encoding** | High cardinality categorical features | > 15 categories |
| **Frequency Encoding** | When category frequency is informative | Any |
| **Binary Encoding** | High cardinality, memory-constrained | > 50 categories |

### 3. Feature Creation (Domain Knowledge)

This is where your understanding of the problem domain produces the most impactful features:

- **Ratios:** debt-to-income, click-through rate, revenue per user
- **Aggregations:** average transaction amount per customer, max purchase in last 30 days
- **Time-based:** day of week, month, time since last event, rolling averages
- **Interactions:** combining two features that together are more predictive than alone
- **Text-derived:** word count, sentiment score, presence of specific keywords

### 4. Feature Selection

Not all features help. Too many features can cause overfitting, increase training time, and make models harder to interpret.

**Filter methods** (fast, independent of model):
- Correlation with target
- Mutual information
- Chi-squared test (categorical features)

**Wrapper methods** (use model performance):
- Recursive Feature Elimination (RFE)
- Forward/backward selection

**Embedded methods** (built into the model):
- L1 (Lasso) regularization
- Tree-based feature importance
- `SelectFromModel` in sklearn

---

## Sklearn Pipelines — The Right Way

### The Problem Without Pipelines

```python
# BAD: Data leakage and maintenance nightmare
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit on train
X_test_scaled = scaler.transform(X_test)         # transform test

encoder = OneHotEncoder()
X_train_encoded = encoder.fit_transform(X_train_cat)
X_test_encoded = encoder.transform(X_test_cat)

# What if you forget to apply the same steps at inference?
# What if you accidentally fit on test data?
```

### The Solution: Pipeline + ColumnTransformer

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Each column type gets its own sub-pipeline
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

# ColumnTransformer routes columns to the right pipeline
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns),
])

# Full pipeline: preprocessing + model in one object
full_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier()),
])

# One call to fit, one call to predict — no leakage possible
full_pipeline.fit(X_train, y_train)
predictions = full_pipeline.predict(X_test)
```

### Benefits of Pipelines

1. **No data leakage** — transformers are fit only on training data during `cross_val_score`
2. **Reproducibility** — the entire preprocessing + model is one serializable object
3. **Clean inference** — `pipeline.predict(raw_data)` handles everything
4. **Easy deployment** — save with `joblib.dump(pipeline, "model.joblib")`

---

## Custom Transformers

When sklearn's built-in transformers are not enough, write your own:

```python
from sklearn.base import BaseEstimator, TransformerMixin

class RatioFeatureCreator(BaseEstimator, TransformerMixin):
    """Creates ratio features from specified column pairs."""

    def __init__(self, ratios: list[tuple[str, str]]):
        self.ratios = ratios  # e.g., [("debt", "income"), ("clicks", "views")]

    def fit(self, X, y=None):
        return self  # nothing to learn

    def transform(self, X):
        X = X.copy()
        for numerator, denominator in self.ratios:
            name = f"{numerator}_per_{denominator}"
            X[name] = X[numerator] / X[denominator].replace(0, np.nan)
        return X
```

**Rules for custom transformers:**
- Always inherit from `BaseEstimator` and `TransformerMixin`
- `fit()` must return `self`
- `transform()` must not modify the input (use `.copy()`)
- Store anything learned during `fit` as attributes ending with `_` (e.g., `self.mean_`)

---

## Data Leakage — The Silent Killer

Data leakage occurs when information from outside the training set is used to create the model. It leads to models that perform great in development but fail in production.

### Common Sources of Leakage

| Source | Example | Fix |
|--------|---------|-----|
| **Preprocessing before split** | Scaling on full dataset | Use Pipeline with cross-validation |
| **Target leakage** | Using a feature derived from the target | Audit feature creation logic |
| **Temporal leakage** | Using future data to predict the past | Always split by time |
| **Train-test contamination** | Duplicate rows across splits | Deduplicate before splitting |

### How to Detect Leakage

- **Suspiciously high accuracy** — if your model is "too good," investigate
- **Features that perfectly correlate with the target** — check correlation matrix
- **Performance drop in production** — the classic symptom of leakage

---

## Practical Checklist

Before building your model, walk through this checklist:

- [ ] Explored distributions of all features (histograms, box plots)
- [ ] Handled missing values with a documented strategy
- [ ] Encoded categorical variables appropriately for the model type
- [ ] Created domain-specific features based on business understanding
- [ ] Checked for data leakage (no future information, no target-derived features)
- [ ] Scaled features if required by the algorithm
- [ ] Removed or flagged low-variance and high-correlation features
- [ ] Wrapped everything in a Pipeline for reproducibility

---

## Further Reading

- [sklearn Pipeline User Guide](https://scikit-learn.org/stable/modules/compose.html)
- [Feature Engineering and Selection (book by Kuhn & Johnson)](http://www.feat.engineering/)
- [Kaggle Feature Engineering Course](https://www.kaggle.com/learn/feature-engineering)


---

*Written by **Mohamed Ali (AbuAli)***
