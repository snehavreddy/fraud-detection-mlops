"""FastAPI readiness and dashboard serving tests."""
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_dashboard_is_served_at_ui_root():
    """The dashboard index is served by the documented /ui/ URL."""
    response = client.get("/ui/")
    assert response.status_code == 200
    assert "Fraud Detection Control Room" in response.text


def test_health_endpoint_reports_model_readiness():
    """Health endpoint returns the documented process/model readiness shape."""
    response = client.get("/health")
    assert response.status_code == 200
    assert "model_ready" in response.json()
