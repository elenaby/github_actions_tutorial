from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "service": "ML Prediction API"
    }


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_prediction():
    response = client.post("/predict", json={"x": 5})
    assert response.status_code == 200
    assert response.json() == {"prediction": 10.0}


def test_negative_prediction():
    response = client.post("/predict", json={"x": -2})
    assert response.status_code == 200
    assert response.json() == {"prediction": -4.0}


def test_invalid_input():
    response = client.post("/predict", json={"x": "abc"})
    assert response.status_code == 422


def test_missing_input():
    response = client.post("/predict", json={})
    assert response.status_code == 422
