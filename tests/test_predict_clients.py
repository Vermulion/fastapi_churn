from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import main
from main import app

client = TestClient(app)

EXAMPLE_CLIENTS = {
    "docs_example": {
        "monthly_fee": 9.99,
        "usage_hours": 27.92,
        "support_requests": 1,
        "account_age_months": 14,
        "failed_payments": 1,
        "region": "america",
        "device_type": "desktop",
        "payment_method": "card",
        "autopay_enabled": 1,
    },
    "long_tenure_autopay": {
        "monthly_fee": 19.99,
        "usage_hours": 30.0,
        "support_requests": 0,
        "account_age_months": 36,
        "failed_payments": 0,
        "region": "europe",
        "device_type": "desktop",
        "payment_method": "card",
        "autopay_enabled": 1,
    },
    "new_many_tickets": {
        "monthly_fee": 49.99,
        "usage_hours": 2.0,
        "support_requests": 5,
        "account_age_months": 1,
        "failed_payments": 2,
        "region": "asia",
        "device_type": "mobile",
        "payment_method": "crypto",
        "autopay_enabled": 0,
    },
    "africa_paypal_tablet": {
        "monthly_fee": 29.99,
        "usage_hours": 15.0,
        "support_requests": 2,
        "account_age_months": 8,
        "failed_payments": 0,
        "region": "africa",
        "device_type": "tablet",
        "payment_method": "paypal",
        "autopay_enabled": 1,
    },
}


def _assert_prediction(body: dict) -> None:
    assert body["churn"] in (0, 1)
    assert set(body["probabilities"]) == {"0", "1"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6


@pytest.fixture
def trained(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "churn_model.joblib")
    response = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {}},
    )
    assert response.status_code == 200
    return client


@pytest.mark.parametrize("name", list(EXAMPLE_CLIENTS))
def test_predict_example_clients(trained, name):
    payload = EXAMPLE_CLIENTS[name]
    response = trained.post("/predict", json=payload)
    body = response.json()
    print(name, body)
    assert response.status_code == 200
    _assert_prediction(response.json())


def test_predict_example_clients_as_batch(trained):
    rows = list(EXAMPLE_CLIENTS.values())
    response = trained.post("/predict", json=rows)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == len(rows)
    for item in data:
        _assert_prediction(item)