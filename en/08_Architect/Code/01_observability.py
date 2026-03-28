"""
LLM Observability Patterns
============================
Demonstrates how to instrument LLM applications with:
- Prometheus metrics (request latency, token usage, error rates)
- OpenTelemetry tracing (end-to-end request flow)
- Structured logging (JSON logs with correlation IDs)

Prerequisites:
    pip install prometheus-client opentelemetry-api opentelemetry-sdk
    pip install opentelemetry-exporter-otlp structlog
"""

import time
import uuid
import json
import logging
from typing import Any
from dataclasses import dataclass, field
from contextlib import contextmanager

# ---------------------------------------------------------------------------
# 1. Prometheus Metrics
# ---------------------------------------------------------------------------

try:
    from prometheus_client import (
        Counter,
        Histogram,
        Gauge,
        Summary,
        start_http_server,
    )

    # Request-level metrics
    LLM_REQUEST_COUNT = Counter(
        "llm_requests_total",
        "Total LLM requests",
        ["model", "endpoint", "status"],
    )

    LLM_REQUEST_LATENCY = Histogram(
        "llm_request_duration_seconds",
        "LLM request latency in seconds",
        ["model", "endpoint"],
        buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
    )

    LLM_TIME_TO_FIRST_TOKEN = Histogram(
        "llm_time_to_first_token_seconds",
        "Time to first token in seconds",
        ["model"],
        buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
    )

    # Token-level metrics
    LLM_TOKENS_USED = Counter(
        "llm_tokens_total",
        "Total tokens consumed",
        ["model", "token_type"],  # token_type: prompt, completion
    )

    # Cost tracking
    LLM_COST_DOLLARS = Counter(
        "llm_cost_dollars_total",
        "Estimated cost in dollars",
        ["model"],
    )

    # Active requests gauge
    LLM_ACTIVE_REQUESTS = Gauge(
        "llm_active_requests",
        "Number of in-flight LLM requests",
        ["model"],
    )

    # Quality metrics
    LLM_QUALITY_SCORE = Summary(
        "llm_quality_score",
        "LLM output quality score (0-1)",
        ["model", "evaluation_method"],
    )

    PROMETHEUS_AVAILABLE = True

except ImportError:
    PROMETHEUS_AVAILABLE = False
    print("[WARN] prometheus_client not installed. Metrics disabled.")


# ---------------------------------------------------------------------------
# 2. OpenTelemetry Tracing
# ---------------------------------------------------------------------------

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        SimpleSpanProcessor,
        ConsoleSpanExporter,
    )

    def setup_tracing(service_name: str = "llm-service") -> trace.Tracer:
        """Initialize OpenTelemetry tracing with console exporter.

        In production, replace ConsoleSpanExporter with OTLPSpanExporter
        to send traces to Jaeger, Tempo, or another backend.
        """
        provider = TracerProvider()
        # Console exporter for development; swap for OTLP in production:
        # from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        # processor = SimpleSpanProcessor(OTLPSpanExporter(endpoint="http://tempo:4317"))
        processor = SimpleSpanProcessor(ConsoleSpanExporter())
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
        return trace.get_tracer(service_name)

    TRACING_AVAILABLE = True

except ImportError:
    TRACING_AVAILABLE = False
    print("[WARN] opentelemetry not installed. Tracing disabled.")


# ---------------------------------------------------------------------------
# 3. Structured Logging
# ---------------------------------------------------------------------------

try:
    import structlog

    def setup_structured_logging():
        """Configure structlog for JSON-formatted, correlation-aware logging."""
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(),
        )
        return structlog.get_logger()

    STRUCTLOG_AVAILABLE = True

except ImportError:
    STRUCTLOG_AVAILABLE = False
    print("[WARN] structlog not installed. Using standard logging.")


# ---------------------------------------------------------------------------
# 4. Unified Observability Wrapper
# ---------------------------------------------------------------------------

# Cost per 1K tokens (example pricing — update for your provider)
COST_PER_1K_TOKENS = {
    "gpt-4o": {"prompt": 0.0025, "completion": 0.01},
    "gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
    "claude-sonnet": {"prompt": 0.003, "completion": 0.015},
}


@dataclass
class LLMRequestMetrics:
    """Captured metrics for a single LLM request."""

    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    model: str = ""
    endpoint: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    time_to_first_token_seconds: float = 0.0
    status: str = "success"
    error: str | None = None
    estimated_cost: float = 0.0


class LLMObservability:
    """Unified observability for LLM applications.

    Combines Prometheus metrics, OpenTelemetry tracing, and structured logging
    into a single interface.

    Usage:
        obs = LLMObservability(service_name="my-llm-app")

        with obs.track_request(model="gpt-4o", endpoint="/chat") as metrics:
            response = call_llm(prompt)
            metrics.prompt_tokens = response.usage.prompt_tokens
            metrics.completion_tokens = response.usage.completion_tokens
    """

    def __init__(self, service_name: str = "llm-service", metrics_port: int = 8000):
        self.service_name = service_name

        # Initialize tracing
        self.tracer = None
        if TRACING_AVAILABLE:
            self.tracer = setup_tracing(service_name)

        # Initialize logging
        self.logger = None
        if STRUCTLOG_AVAILABLE:
            self.logger = setup_structured_logging()
        else:
            self.logger = logging.getLogger(service_name)
            logging.basicConfig(level=logging.INFO)

        # Start Prometheus metrics server
        if PROMETHEUS_AVAILABLE:
            try:
                start_http_server(metrics_port)
                self.logger.info(
                    "prometheus_metrics_started", port=metrics_port
                ) if STRUCTLOG_AVAILABLE else self.logger.info(
                    f"Prometheus metrics on port {metrics_port}"
                )
            except OSError:
                # Port already in use (e.g., multiple instances)
                pass

    @contextmanager
    def track_request(self, model: str, endpoint: str = "/generate"):
        """Context manager that tracks an LLM request across all observability pillars.

        Yields an LLMRequestMetrics object. Populate token counts and other
        fields inside the context block; metrics are emitted on exit.
        """
        metrics = LLMRequestMetrics(model=model, endpoint=endpoint)
        start_time = time.perf_counter()

        # Start trace span
        span = None
        if self.tracer:
            span = self.tracer.start_span(
                f"llm.{endpoint}",
                attributes={
                    "llm.model": model,
                    "llm.request_id": metrics.request_id,
                },
            )

        # Increment active requests
        if PROMETHEUS_AVAILABLE:
            LLM_ACTIVE_REQUESTS.labels(model=model).inc()

        try:
            yield metrics
        except Exception as e:
            metrics.status = "error"
            metrics.error = str(e)
            raise
        finally:
            metrics.latency_seconds = time.perf_counter() - start_time

            # Calculate cost
            if model in COST_PER_1K_TOKENS:
                pricing = COST_PER_1K_TOKENS[model]
                metrics.estimated_cost = (
                    metrics.prompt_tokens / 1000 * pricing["prompt"]
                    + metrics.completion_tokens / 1000 * pricing["completion"]
                )

            # Emit Prometheus metrics
            self._emit_prometheus_metrics(metrics)

            # Set trace span attributes and end
            if span:
                span.set_attribute("llm.prompt_tokens", metrics.prompt_tokens)
                span.set_attribute("llm.completion_tokens", metrics.completion_tokens)
                span.set_attribute("llm.latency_seconds", metrics.latency_seconds)
                span.set_attribute("llm.status", metrics.status)
                span.set_attribute("llm.cost_dollars", metrics.estimated_cost)
                if metrics.error:
                    span.set_attribute("llm.error", metrics.error)
                span.end()

            # Emit structured log
            self._emit_log(metrics)

    def record_quality_score(
        self, model: str, score: float, method: str = "llm_judge"
    ):
        """Record a quality score for an LLM response."""
        if PROMETHEUS_AVAILABLE:
            LLM_QUALITY_SCORE.labels(model=model, evaluation_method=method).observe(
                score
            )
        log_data = {"model": model, "quality_score": score, "method": method}
        if STRUCTLOG_AVAILABLE and self.logger:
            self.logger.info("quality_score_recorded", **log_data)

    def _emit_prometheus_metrics(self, metrics: LLMRequestMetrics):
        if not PROMETHEUS_AVAILABLE:
            return

        LLM_REQUEST_COUNT.labels(
            model=metrics.model,
            endpoint=metrics.endpoint,
            status=metrics.status,
        ).inc()

        LLM_REQUEST_LATENCY.labels(
            model=metrics.model,
            endpoint=metrics.endpoint,
        ).observe(metrics.latency_seconds)

        if metrics.time_to_first_token_seconds > 0:
            LLM_TIME_TO_FIRST_TOKEN.labels(model=metrics.model).observe(
                metrics.time_to_first_token_seconds
            )

        LLM_TOKENS_USED.labels(model=metrics.model, token_type="prompt").inc(
            metrics.prompt_tokens
        )
        LLM_TOKENS_USED.labels(model=metrics.model, token_type="completion").inc(
            metrics.completion_tokens
        )

        if metrics.estimated_cost > 0:
            LLM_COST_DOLLARS.labels(model=metrics.model).inc(metrics.estimated_cost)

        LLM_ACTIVE_REQUESTS.labels(model=metrics.model).dec()

    def _emit_log(self, metrics: LLMRequestMetrics):
        log_data = {
            "request_id": metrics.request_id,
            "model": metrics.model,
            "endpoint": metrics.endpoint,
            "prompt_tokens": metrics.prompt_tokens,
            "completion_tokens": metrics.completion_tokens,
            "total_tokens": metrics.prompt_tokens + metrics.completion_tokens,
            "latency_seconds": round(metrics.latency_seconds, 4),
            "status": metrics.status,
            "estimated_cost_usd": round(metrics.estimated_cost, 6),
        }
        if metrics.error:
            log_data["error"] = metrics.error

        if STRUCTLOG_AVAILABLE and self.logger:
            self.logger.info("llm_request_completed", **log_data)
        elif self.logger:
            self.logger.info(json.dumps(log_data))


# ---------------------------------------------------------------------------
# 5. RAG-Specific Observability
# ---------------------------------------------------------------------------


class RAGObservability(LLMObservability):
    """Extended observability for RAG pipelines.

    Adds tracing for retrieval, augmentation, and generation stages.
    """

    @contextmanager
    def track_retrieval(self, request_id: str, source: str = "vector_db"):
        """Track the retrieval stage of a RAG pipeline."""
        start = time.perf_counter()
        span = None
        if self.tracer:
            span = self.tracer.start_span(
                "rag.retrieval",
                attributes={"rag.source": source, "rag.request_id": request_id},
            )

        result = {"num_documents": 0, "latency": 0.0}
        try:
            yield result
        finally:
            result["latency"] = time.perf_counter() - start
            if span:
                span.set_attribute("rag.num_documents", result["num_documents"])
                span.set_attribute("rag.retrieval_latency", result["latency"])
                span.end()

            if STRUCTLOG_AVAILABLE and self.logger:
                self.logger.info(
                    "rag_retrieval_completed",
                    request_id=request_id,
                    source=source,
                    num_documents=result["num_documents"],
                    latency_seconds=round(result["latency"], 4),
                )

    @contextmanager
    def track_generation(self, request_id: str, model: str):
        """Track the generation stage of a RAG pipeline."""
        metrics = LLMRequestMetrics(request_id=request_id, model=model, endpoint="rag")
        start = time.perf_counter()
        span = None
        if self.tracer:
            span = self.tracer.start_span(
                "rag.generation",
                attributes={"llm.model": model, "rag.request_id": request_id},
            )

        try:
            yield metrics
        finally:
            metrics.latency_seconds = time.perf_counter() - start
            if span:
                span.set_attribute("llm.prompt_tokens", metrics.prompt_tokens)
                span.set_attribute("llm.completion_tokens", metrics.completion_tokens)
                span.end()
            self._emit_log(metrics)


# ---------------------------------------------------------------------------
# 6. Example Usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("LLM Observability Patterns — Demo")
    print("=" * 60)

    # Initialize observability
    obs = LLMObservability(service_name="demo-llm-app", metrics_port=8099)

    # --- Example 1: Basic LLM request tracking ---
    print("\n--- Example 1: Track a basic LLM request ---")
    with obs.track_request(model="gpt-4o", endpoint="/chat") as m:
        # Simulate an LLM call
        time.sleep(0.1)
        m.prompt_tokens = 150
        m.completion_tokens = 80

    # --- Example 2: RAG pipeline tracking ---
    print("\n--- Example 2: Track a RAG pipeline ---")
    rag_obs = RAGObservability(service_name="demo-rag-app", metrics_port=8100)

    request_id = str(uuid.uuid4())

    with rag_obs.track_retrieval(request_id=request_id, source="chroma") as retrieval:
        # Simulate vector search
        time.sleep(0.05)
        retrieval["num_documents"] = 5

    with rag_obs.track_generation(request_id=request_id, model="gpt-4o") as gen:
        # Simulate generation
        time.sleep(0.1)
        gen.prompt_tokens = 800
        gen.completion_tokens = 200

    # --- Example 3: Quality tracking ---
    print("\n--- Example 3: Record quality score ---")
    obs.record_quality_score(model="gpt-4o", score=0.85, method="llm_judge")

    # --- Example 4: Error tracking ---
    print("\n--- Example 4: Track an error ---")
    try:
        with obs.track_request(model="gpt-4o", endpoint="/chat") as m:
            m.prompt_tokens = 100
            raise TimeoutError("LLM request timed out after 30s")
    except TimeoutError:
        pass  # Error is captured in metrics

    print("\n" + "=" * 60)
    print("Demo complete. In production:")
    print("  - Prometheus metrics at http://localhost:8099/metrics")
    print("  - Traces exported to your OTLP backend")
    print("  - Structured logs in JSON format to stdout")
    print("=" * 60)


# ---
# Written by Mohamed Ali (AbuAli)
