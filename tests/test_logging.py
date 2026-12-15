import logging

import pytest
from fastapi.testclient import TestClient

from history import TrainingHistoryStore
import main
from dataset import ChurnDataset

CSV_HEADER = (
    "monthly_fee,usage_hours,support_requests,account_age_months,"
    "failed_payments,region,device_type,payment_method,autopay_enabled,churn\n"
)
CSV_ROW = "9.99,27.92,1,14,1,america,desktop,card,1,0\n"

PREDICT_BODY = {
    "monthly_fee": 9.99,
    "usage_hours": 27.92,
    "support_requests": 1,
    "account_age_months": 14,
    "failed_payments": 1,
    "region": "america",
    "device_type": "desktop",
    "payment_method": "card",
    "autopay_enabled": 1,
}

@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Подменяет пути к модели и истории на временные файлы pytest."""
    model_file = tmp_path / "churn_model.joblib"
    history_file = tmp_path / "training_history.json"
    store = TrainingHistoryStore(history_file)

    monkeypatch.setattr(main, "MODEL_PATH", model_file)
    monkeypatch.setattr(main, "history_store", store)
    monkeypatch.setattr(main, "clf_fitted", None)
    monkeypatch.setattr(main, "model_trained_at", None)
    monkeypatch.setattr(main, "model_metrics", None)

    return store, history_file

def test_dataset_loaded_logs_row_count_only(tmp_path, caplog):
    csv_path = tmp_path / "churn.csv"
    csv_path.write_text(CSV_HEADER + CSV_ROW)
    with caplog.at_level(logging.INFO, logger="churn"):
        ChurnDataset(csv_path)
    assert any(
        r.levelname == "INFO" and "dataset loaded rows=1" in r.message
        for r in caplog.records
    )
    assert "9.99" not in caplog.text
    assert "card" not in caplog.text


def test_missing_csv_logs_error(tmp_path, caplog):
    with caplog.at_level(logging.ERROR, logger="churn"):
        ChurnDataset(tmp_path / "missing.csv")
    assert any(
        r.levelname == "ERROR" and "dataset not ready" in r.message
        for r in caplog.records
    )


def test_missing_model_at_startup_is_info(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(main, "clf_fitted", None)
    with caplog.at_level(logging.INFO, logger="churn"):
        with TestClient(main.app):
            pass
    assert any(
        r.levelname == "INFO" and r.message == "no model loaded"
        for r in caplog.records
    )
    assert not any(
        r.levelname == "ERROR" and "model" in r.message for r in caplog.records
    )


def test_train_and_predict_do_not_log_client_fields(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "churn_model.joblib")
    monkeypatch.setattr(main, "clf_fitted", None)
    with caplog.at_level(logging.INFO, logger="churn"):
        with TestClient(main.app) as client:
            trained = client.post(
                "/model/train",
                json={"model_type": "logreg", "hyperparameters": {}},
            )
            assert trained.status_code == 200
            predicted = client.post("/predict", json=PREDICT_BODY)
            assert predicted.status_code == 200
    assert any(
        r.levelname == "INFO" and "model trained model_type=logreg" in r.message
        for r in caplog.records
    )
    assert any(
        r.levelname == "INFO" and "predict rows=1" in r.message
        for r in caplog.records
    )
    assert "card" not in caplog.text


def test_invalid_predict_body_logs_warning_without_value(caplog):
    body = dict(PREDICT_BODY)
    body["monthly_fee"] = "not-a-number"
    with caplog.at_level(logging.WARNING, logger="churn"):
        with TestClient(main.app) as client:
            response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert any(
        r.levelname == "WARNING" and "monthly_fee" in r.message
        for r in caplog.records
    )
    assert "not-a-number" not in caplog.text