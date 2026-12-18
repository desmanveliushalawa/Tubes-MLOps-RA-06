from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "status" in resp.json()


def test_predict_rejects_invalid_payload():
    resp = client.post("/predict", json={"hotel": "City Hotel"})
    assert resp.status_code == 422
