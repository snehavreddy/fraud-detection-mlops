"""Prometheus instrumentation."""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter("fraud_api_requests_total", "HTTP requests", ["method", "endpoint", "status"])
LATENCY = Histogram("fraud_api_request_latency_seconds", "Request latency")
PREDICTIONS = Counter("fraud_predictions_total", "Predictions by class", ["classification"])
ERRORS = Counter("fraud_api_errors_total", "API errors")


def metrics_response():
    """Return Prometheus text exposition."""
    return generate_latest(), CONTENT_TYPE_LATEST
