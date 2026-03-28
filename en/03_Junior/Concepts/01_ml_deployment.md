# ML Deployment

> Taking a model from a Jupyter notebook to a reliable production service is an entirely different skill from training it. This guide covers the core concepts you need.

---

## The Deployment Gap

Most ML tutorials end with `model.predict()` in a notebook. But a model that only lives in a notebook delivers zero business value. Deployment is what bridges the gap between "it works on my laptop" and "it serves 10,000 requests per minute."

---

## Serving Patterns

### 1. Online (Real-Time) Serving

The model runs behind an API and returns predictions on demand.

```
Client --> HTTP Request --> API Server --> Model.predict() --> Response
```

**When to use:**
- User-facing features (fraud detection, recommendations, search ranking)
- Low-latency requirements (< 100ms)
- Predictions depend on the latest user input

**Technologies:** FastAPI, Flask, TensorFlow Serving, TorchServe, Triton

### 2. Batch Serving

The model processes a large dataset on a schedule and writes predictions to a database.

```
Scheduler (cron) --> Load data --> Model.predict(batch) --> Write to DB
```

**When to use:**
- Predictions do not need to be real-time (daily churn scores, weekly recommendations)
- Large volumes of data (millions of rows)
- Cost optimization (batch is cheaper than keeping an API running)

**Technologies:** Airflow, Spark, AWS Batch, cron jobs

### 3. Streaming Serving

The model processes events as they arrive from a message queue.

```
Event Stream (Kafka) --> Consumer --> Model.predict() --> Output Stream
```

**When to use:**
- Near-real-time requirements with high throughput
- Event-driven architectures
- IoT or sensor data

---

## Model Serialization

Serialization converts a trained model object into a file that can be loaded later.

| Format | Pros | Cons | Best For |
|--------|------|------|----------|
| **pickle** | Python-native, works with anything | Python-version dependent, security risks | Quick prototyping |
| **joblib** | Efficient for large NumPy arrays | Same as pickle | sklearn pipelines |
| **ONNX** | Framework-agnostic, optimized runtime | Not all ops supported, conversion overhead | Cross-framework deployment |
| **TorchScript** | Optimized PyTorch inference | PyTorch only | PyTorch models |
| **SavedModel** | TensorFlow standard, TF Serving ready | TensorFlow only | TensorFlow models |

### Best Practices for Serialization

1. **Save the entire pipeline**, not just the model. Include preprocessing.
2. **Version your artifacts.** Use a naming convention: `model_v2.3.1_2026-03-15.joblib`
3. **Test the loaded model.** After saving, load it in a fresh session and verify predictions match.
4. **Pin your dependencies.** A model saved with sklearn 1.4 may not load with sklearn 1.5.

---

## FastAPI for ML Serving

FastAPI is the standard choice for ML APIs in Python because of its speed, automatic validation, and auto-generated documentation.

### Minimal Example

```python
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.joblib")

class PredictionRequest(BaseModel):
    feature_1: float
    feature_2: float

class PredictionResponse(BaseModel):
    prediction: int
    probability: float

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    X = [[request.feature_1, request.feature_2]]
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0, 1]
    return PredictionResponse(prediction=int(pred), probability=float(prob))
```

### Production Checklist for ML APIs

- [ ] **Input validation** with Pydantic (type checks, range constraints)
- [ ] **Health check endpoint** (`GET /health`) for load balancers
- [ ] **Error handling** with proper HTTP status codes (400, 422, 500, 503)
- [ ] **Logging** of predictions, latencies, and errors
- [ ] **Model versioning** returned in every response
- [ ] **Graceful startup** (load model before accepting traffic)
- [ ] **Timeouts** to prevent slow requests from blocking the server

---

## Docker for ML

Docker solves "it works on my machine" by packaging your code, model, and dependencies into a portable container.

### Anatomy of an ML Dockerfile

```dockerfile
# Use a slim Python base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model
COPY app/ ./app/
COPY model.joblib .

# Expose the API port
EXPOSE 8000

# Run the API server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Best Practices for ML

1. **Use multi-stage builds** to separate build-time dependencies from runtime
2. **Order layers by change frequency** (requirements.txt changes less often than code)
3. **Use slim/alpine base images** to reduce image size
4. **Never store secrets in the image** (use environment variables or secrets managers)
5. **Pin all dependency versions** in requirements.txt
6. **Set resource limits** (memory, CPU) appropriate for your model's inference needs

---

## CI/CD for ML

Continuous Integration / Continuous Deployment for ML extends traditional CI/CD with model-specific concerns.

### What to Test in ML CI

| Test Type | What It Checks | Example |
|-----------|---------------|---------|
| **Unit tests** | Individual functions work | Feature engineering logic |
| **Integration tests** | Components work together | Pipeline loads and predicts |
| **Data validation** | Input data meets expectations | Schema checks, range checks |
| **Model validation** | Model meets quality thresholds | AUC > 0.85 on validation set |
| **API contract tests** | API returns correct schema | Response matches Pydantic model |

### Example GitHub Actions Workflow

```yaml
name: ML Pipeline CI
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: pytest tests/ -v
      - run: python scripts/validate_model.py  # check model quality
```

---

## Monitoring and Drift Detection

Deploying a model is not the end -- it is the beginning of a new set of responsibilities.

### What to Monitor

| Metric | Why | Tool |
|--------|-----|------|
| **Prediction latency** | SLA compliance | Prometheus + Grafana |
| **Error rate** | Service reliability | Application logs |
| **Prediction distribution** | Model behavior changes | Evidently, WhyLabs |
| **Data drift** | Input data has changed | Evidently, Great Expectations |
| **Model performance** | Accuracy degradation | Custom dashboards (requires labels) |

### Data Drift

Data drift occurs when the statistical properties of the input data change over time compared to the training data.

**Types of drift:**
- **Covariate drift:** Input feature distributions change (e.g., user demographics shift)
- **Concept drift:** The relationship between features and target changes (e.g., fraud patterns evolve)
- **Label drift:** The target distribution changes (e.g., default rate increases during a recession)

**Detection approaches:**
- Statistical tests (KS test, chi-squared, PSI)
- Distribution comparison dashboards
- Automated alerts when drift exceeds a threshold

---

## A/B Testing for ML Models

Before replacing a production model, validate that the new model actually performs better with real users.

### Design Principles

1. **Randomize** users into control (old model) and treatment (new model) groups
2. **Choose a primary metric** before starting (conversion rate, revenue, engagement)
3. **Calculate sample size** needed for statistical significance
4. **Run long enough** to capture weekly patterns and edge cases
5. **Monitor guardrail metrics** (latency, error rate) alongside the primary metric

### Common Pitfalls

- **Peeking at results too early** (inflates false positive rate)
- **Not accounting for novelty effects** (users may behave differently simply because something changed)
- **Testing too many variants** without correction for multiple comparisons

---

## Key Takeaways

1. **Deployment is a skill**, not an afterthought. Budget time for it.
2. **Use Pipelines for serialization** so preprocessing and model travel together.
3. **Validate inputs aggressively** at the API boundary.
4. **Monitor everything** -- models degrade silently.
5. **Automate with CI/CD** so deployments are repeatable and tested.
6. **Start simple** (FastAPI + Docker), then add complexity (Kubernetes, feature stores) as needed.

---

## Further Reading

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Docker for Data Science (book)](https://www.manning.com/books/docker-for-data-science)
- [Designing Machine Learning Systems (Chip Huyen)](https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/)
- [Made With ML — MLOps Course](https://madewithml.com/)
- [Evidently AI — Open Source ML Monitoring](https://www.evidentlyai.com/)


---

*Written by **Mohamed Ali (AbuAli)***
