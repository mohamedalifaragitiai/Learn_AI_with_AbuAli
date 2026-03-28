"""
Level 03 — FastAPI Model Serving Endpoint
==========================================

A production-ready FastAPI application for serving ML model predictions.
Demonstrates input validation, error handling, health checks, logging,
model versioning, and async request handling.

Run with:
    uvicorn 01_fastapi_ml_serving:app --host 0.0.0.0 --port 8000 --reload

Topics covered:
    - Pydantic schemas for request/response validation
    - Model loading and lifecycle management
    - Health check and readiness endpoints
    - Structured logging
    - Graceful error handling
    - Batch prediction support
    - Model metadata and versioning
"""

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml-serving")


# ---------------------------------------------------------------------------
# Pydantic Schemas — define the API contract
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    """Single prediction request with input validation."""

    age: int = Field(..., ge=18, le=100, description="Customer age")
    income: float = Field(..., gt=0, description="Annual income in USD")
    debt_ratio: float = Field(..., ge=0, le=1, description="Debt-to-income ratio (0-1)")
    num_open_accounts: int = Field(..., ge=0, description="Number of open credit accounts")
    employment_length: Optional[float] = Field(
        None, ge=0, description="Years of employment (null if unknown)"
    )
    home_ownership: str = Field(..., description="RENT, OWN, MORTGAGE, or OTHER")
    loan_purpose: str = Field(..., description="Purpose of the loan")
    education: str = Field(..., description="Highest education level")

    @field_validator("home_ownership")
    @classmethod
    def validate_home_ownership(cls, v: str) -> str:
        allowed = {"RENT", "OWN", "MORTGAGE", "OTHER"}
        v_upper = v.upper()
        if v_upper not in allowed:
            raise ValueError(f"Must be one of {allowed}, got '{v}'")
        return v_upper

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 35,
                    "income": 55000.0,
                    "debt_ratio": 0.35,
                    "num_open_accounts": 4,
                    "employment_length": 7.0,
                    "home_ownership": "MORTGAGE",
                    "loan_purpose": "debt_consolidation",
                    "education": "bachelors",
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Response with prediction, probability, and metadata."""

    prediction: int = Field(..., description="0 = no default, 1 = default")
    probability: float = Field(..., description="Probability of default (0-1)")
    model_version: str
    latency_ms: float = Field(..., description="Inference latency in milliseconds")


class BatchPredictionRequest(BaseModel):
    """Batch prediction: multiple instances at once."""

    instances: list[PredictionRequest] = Field(
        ..., min_length=1, max_length=1000,
        description="List of prediction requests (max 1000)",
    )


class BatchPredictionResponse(BaseModel):
    """Batch prediction results."""

    predictions: list[PredictionResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_version: Optional[str]
    timestamp: str


# ---------------------------------------------------------------------------
# Model Manager — handles loading, versioning, and prediction
# ---------------------------------------------------------------------------

class ModelManager:
    """
    Manages the ML model lifecycle.

    In production, this would integrate with a model registry (MLflow, S3, etc.)
    For this example, it loads from a local file.
    """

    def __init__(self):
        self.model = None
        self.model_version: Optional[str] = None
        self.loaded_at: Optional[datetime] = None

    def load(self, model_path: str = "pipeline.joblib"):
        """Load a serialized sklearn pipeline."""
        path = Path(model_path)
        if not path.exists():
            logger.warning(
                f"Model file not found at {path}. "
                "Running in demo mode with a dummy model."
            )
            self._load_dummy_model()
            return

        self.model = joblib.load(path)
        self.model_version = f"v1.0.0-{path.stat().st_mtime_ns}"
        self.loaded_at = datetime.now(timezone.utc)
        logger.info(f"Model loaded from {path} (version: {self.model_version})")

    def _load_dummy_model(self):
        """Create a dummy pipeline for demonstration when no model file exists."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        # Minimal dummy — in reality, use the full pipeline from Level 02
        self.model = "dummy"
        self.model_version = "dummy-v0.0.1"
        self.loaded_at = datetime.now(timezone.utc)
        logger.info("Dummy model loaded for demonstration")

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, request: PredictionRequest) -> tuple[int, float]:
        """Run prediction on a single instance. Returns (class, probability)."""
        if not self.is_ready:
            raise RuntimeError("Model not loaded")

        # Convert request to DataFrame (pipeline expects a DataFrame)
        input_df = pd.DataFrame([request.model_dump()])

        if self.model == "dummy":
            # Dummy prediction for demo purposes
            prob = min(max(request.debt_ratio * 0.8 + 0.1, 0.0), 1.0)
            pred = int(prob > 0.5)
            return pred, round(prob, 4)

        pred = self.model.predict(input_df)[0]
        prob = self.model.predict_proba(input_df)[0, 1]
        return int(pred), round(float(prob), 4)


# ---------------------------------------------------------------------------
# Application Setup with Lifespan
# ---------------------------------------------------------------------------

model_manager = ModelManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    logger.info("Starting ML Serving API...")
    model_manager.load()
    yield
    logger.info("Shutting down ML Serving API...")


app = FastAPI(
    title="ML Credit Risk Prediction API",
    description=(
        "Production-ready API for credit default prediction. "
        "Built as part of the AI-LearningForAll Level 03 curriculum."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint.

    Used by load balancers and container orchestrators (Docker, K8s)
    to determine if the service is alive and ready to serve traffic.
    """
    return HealthResponse(
        status="healthy" if model_manager.is_ready else "unhealthy",
        model_loaded=model_manager.is_ready,
        model_version=model_manager.model_version,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(request: PredictionRequest):
    """
    Single prediction endpoint.

    Accepts customer features and returns a default probability
    along with the binary prediction and model metadata.
    """
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Service is not ready.",
        )

    start = time.perf_counter()

    try:
        prediction, probability = model_manager.predict(request)
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}",
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    logger.info(
        f"Prediction served | prob={probability:.4f} | "
        f"class={prediction} | latency={latency_ms}ms"
    )

    return PredictionResponse(
        prediction=prediction,
        probability=probability,
        model_version=model_manager.model_version or "unknown",
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction endpoint.

    Accepts up to 1000 instances in a single request.
    More efficient than calling /predict in a loop.
    """
    if not model_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Service is not ready.",
        )

    start = time.perf_counter()
    results = []

    for instance in request.instances:
        t0 = time.perf_counter()
        try:
            prediction, probability = model_manager.predict(instance)
        except Exception as e:
            logger.error(f"Batch prediction failed for instance: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Prediction error: {str(e)}",
            )
        item_latency = round((time.perf_counter() - t0) * 1000, 2)

        results.append(PredictionResponse(
            prediction=prediction,
            probability=probability,
            model_version=model_manager.model_version or "unknown",
            latency_ms=item_latency,
        ))

    total_latency = round((time.perf_counter() - start) * 1000, 2)

    logger.info(
        f"Batch prediction served | count={len(results)} | "
        f"total_latency={total_latency}ms"
    )

    return BatchPredictionResponse(
        predictions=results,
        total_latency_ms=total_latency,
    )


# ---------------------------------------------------------------------------
# Run directly for quick testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    print("Starting ML Serving API on http://localhost:8000")
    print("Interactive docs at http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)


# ---
# Written by Mohamed Ali (AbuAli)
