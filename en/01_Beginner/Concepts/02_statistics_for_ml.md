# Statistics for Machine Learning

## Why Statistics Matters

Every ML model is a statistical model. Understanding statistics helps you:
- Choose the right model for your data
- Interpret results correctly
- Avoid common traps (p-hacking, spurious correlations)

---

## Core Concepts

### 1. Descriptive Statistics

| Measure | What it tells you | When to use |
|---------|-------------------|-------------|
| **Mean** | Central tendency | Normally distributed data |
| **Median** | Central tendency (robust) | Skewed data or outliers present |
| **Std Dev** | Spread of data | How variable your data is |
| **Variance** | Spread (squared) | Used in many ML formulas |
| **IQR** | Middle 50% range | Outlier detection |

```python
import numpy as np

data = np.array([23, 25, 28, 30, 32, 35, 38, 120])  # Note the outlier

mean = np.mean(data)      # 41.375 — pulled by outlier
median = np.median(data)  # 31.0 — robust to outlier
std = np.std(data)        # 29.8 — high because of outlier
```

### 2. Probability Distributions

**Normal (Gaussian) Distribution**
- Bell-shaped, symmetric
- Defined by mean (μ) and std (σ)
- ~68% of data within 1σ, ~95% within 2σ
- Many ML algorithms assume normally distributed features

**Bernoulli & Binomial**
- Binary outcomes (yes/no, click/no-click)
- Foundation for logistic regression

**Uniform Distribution**
- All values equally likely
- Used for random initialization

### 3. Correlation vs Causation

```python
# Correlation measures LINEAR relationship between two variables
correlation = np.corrcoef(feature, target)[0, 1]

# correlation = 1.0  → perfect positive linear relationship
# correlation = 0.0  → no linear relationship
# correlation = -1.0 → perfect negative linear relationship
```

**Critical rule:** Correlation does NOT imply causation.
- Ice cream sales and drowning deaths are correlated (both increase in summer)
- This doesn't mean ice cream causes drowning

### 4. Hypothesis Testing (Intuition)

The core idea: **Is this pattern real, or just noise?**

- **Null hypothesis (H0):** "There is no real effect/difference"
- **p-value:** Probability of seeing this result IF H0 is true
- **p < 0.05:** We reject H0 (the effect is likely real)

In ML terms:
- "Is my model actually better than random guessing?"
- "Is the difference between Model A and Model B statistically significant?"

### 5. Bayes' Theorem

```
P(A|B) = P(B|A) × P(A) / P(B)
```

Practical example — spam detection:
- P(spam | contains "free") = P("free" | spam) × P(spam) / P("free")

This is the foundation of Naive Bayes classifiers.

---

## Statistics in the ML Workflow

| ML Step | Statistical Concept |
|---------|-------------------|
| EDA | Descriptive stats, distributions, correlations |
| Feature selection | Correlation, mutual information, chi-squared |
| Model evaluation | Confidence intervals, significance tests |
| A/B testing | Hypothesis testing, p-values |
| Anomaly detection | Standard deviation, percentiles |

---

## Common Traps

1. **Looking at mean without checking distribution** — always plot your data first
2. **Ignoring class imbalance** — 99% accuracy is meaningless if 99% of data is one class
3. **Multiple comparisons** — testing many features increases false positive rate
4. **Small sample sizes** — results are unreliable with too little data


---

*Written by **Mohamed Ali (AbuAli)***
