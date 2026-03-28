# Level 03: Junior — APIs, Deployment, Model Serving & MLOps Basics

> **Goal:** Take your models out of notebooks and into production. Learn to serve models via APIs, containerize with Docker, automate pipelines, and monitor deployed models.

---

## Prerequisites

- Level 02 complete (feature pipelines, gradient boosting, MLflow, Optuna)
- Comfortable building end-to-end ML pipelines in Python
- Basic understanding of HTTP and REST APIs
- Command-line proficiency (navigating, running scripts)

## Learning Outcomes

By the end of this level, you will be able to:

1. Serve ML models as REST APIs using FastAPI
2. Containerize ML applications with Docker
3. Serialize and version models for deployment (pickle, joblib, ONNX)
4. Set up CI/CD pipelines for ML projects
5. Version data and pipelines with DVC
6. Monitor model performance and detect data drift
7. Design and interpret A/B tests for ML models

---

## Roadmap

```mermaid
graph LR
    A[Model Serialization] --> B[FastAPI for ML]
    B --> C[Docker & Containers]
    C --> D[CI/CD for ML]
    D --> E[Data & Pipeline Versioning — DVC]
    E --> F[Monitoring & Drift Detection]
    F --> G[A/B Testing]
    G --> H[Projects]
```

---

## Curriculum

### Week 1-2: Model Serving with FastAPI
| Topic | File | Description |
|-------|------|-------------|
| ML Deployment Concepts | [Concepts/01_ml_deployment.md](Concepts/01_ml_deployment.md) | Serialization formats, serving patterns, latency vs throughput |
| FastAPI Model Serving | [Code/01_fastapi_ml_serving.py](Code/01_fastapi_ml_serving.py) | Build a prediction API with input validation, error handling, async |
| Model Serialization | [Code/02_model_serialization.py](Code/02_model_serialization.py) | Pickle, joblib, ONNX — tradeoffs and best practices |

### Week 3-4: Docker & Containerization
| Topic | File | Description |
|-------|------|-------------|
| Docker for ML | [Concepts/02_docker_for_ml.md](Concepts/02_docker_for_ml.md) | Dockerfiles, layers, multi-stage builds, best practices |
| Containerized ML App | [Code/03_docker_ml_app.py](Code/03_docker_ml_app.py) | Dockerfile + app code for a containerized prediction service |
| Docker Compose | [Code/04_docker_compose.py](Code/04_docker_compose.py) | Multi-container setups: API + model + monitoring |

### Week 5-6: CI/CD, DVC & MLOps Foundations
| Topic | File | Description |
|-------|------|-------------|
| CI/CD for ML | [Concepts/03_cicd_for_ml.md](Concepts/03_cicd_for_ml.md) | GitHub Actions, testing ML code, automated retraining triggers |
| DVC Pipelines | [Code/05_dvc_pipelines.py](Code/05_dvc_pipelines.py) | Data versioning, pipeline stages, reproducible experiments |
| Monitoring & Drift | [Code/06_monitoring_drift.py](Code/06_monitoring_drift.py) | Evidently AI for data drift, model performance tracking |

### Week 7-8: A/B Testing & Projects
| Topic | File | Description |
|-------|------|-------------|
| A/B Testing for ML | [Concepts/04_ab_testing.md](Concepts/04_ab_testing.md) | Experiment design, statistical significance, multi-armed bandits |
| A/B Test Analysis | [Code/07_ab_testing.py](Code/07_ab_testing.py) | Implement and analyze an A/B test for model comparison |

### Projects
| Project | Description |
|---------|-------------|
| [ML Prediction API with Docker](Projects/project_01_ml_api_docker/) | Full prediction service: FastAPI + Docker + health checks + logging |
| [Automated ML Pipeline with DVC](Projects/project_02_automated_pipeline/) | DVC-managed pipeline with CI/CD, automated retraining, and drift alerts |

---

## Exercises

| Exercise | Topic | Difficulty |
|----------|-------|------------|
| [Exercise 1](Exercises/exercise_01_fastapi.py) | Build a prediction endpoint with validation | Medium |
| [Exercise 2](Exercises/exercise_02_docker.py) | Write a Dockerfile for an ML service | Medium |
| [Exercise 3](Exercises/exercise_03_cicd.py) | Create a GitHub Actions workflow for ML testing | Medium-Hard |
| [Exercise 4](Exercises/exercise_04_dvc.py) | Set up DVC for data and model versioning | Hard |
| [Exercise 5](Exercises/exercise_05_monitoring.py) | Build a drift detection dashboard | Hard |

---

## What You Should Know Before Moving On

- [ ] You can serve any sklearn/XGBoost model via a FastAPI endpoint with proper validation
- [ ] You can write a Dockerfile that builds a reproducible ML service
- [ ] You understand model serialization tradeoffs (pickle vs joblib vs ONNX)
- [ ] You can set up a basic CI/CD pipeline that tests and validates ML code
- [ ] You can use DVC to version datasets and pipeline stages
- [ ] You understand data drift and know how to detect it with tools like Evidently
- [ ] You can design an A/B test and determine statistical significance

## Common Mistakes at This Level

1. **Serving a model without input validation** — Always validate request schemas. Garbage in, garbage out.
2. **Huge Docker images** — Use multi-stage builds and slim base images. A 5 GB image is not production-ready.
3. **No health check endpoint** — Load balancers and orchestrators need `/health` to know your service is alive.
4. **Ignoring model versioning** — You must know exactly which model version is serving predictions right now.
5. **Testing only the model, not the pipeline** — Test data preprocessing, serialization, and API contract too.
6. **Deploying without monitoring** — If you cannot tell when your model degrades, you should not deploy it.
7. **Confusing statistical significance with practical significance** — A statistically significant 0.01% lift may not be worth the complexity.

## Interview Questions

1. How do you serve an ML model as a REST API? Walk through the full architecture.
2. What is the difference between online (real-time) and batch prediction? When would you use each?
3. Explain your Dockerfile for an ML service. How do you keep the image small?
4. How do you version ML models in production? What metadata do you track?
5. What is data drift? How do you detect it and what do you do when it happens?
6. Explain CI/CD for ML. How does it differ from traditional software CI/CD?
7. What is DVC and why is it useful for ML projects?
8. How do you design an A/B test to compare two ML models? What sample size do you need?
9. What serialization format would you choose for deploying a tree-based model? Why?
10. How do you handle model rollback if a newly deployed model underperforms?

---

**Previous Level:** [02_Graduate ←](../02_Graduate/) | **Next Level:** [04_Mid_Senior — RAG Systems & LLM Integration →](../04_Mid_Senior/)


---

*Written by **Mohamed Ali (AbuAli)***
