import pytest
from fastapi.testclient import TestClient

import main
from history import TrainingHistoryStore


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Point the model and history at temp files so /health tests do not touch models/."""
    model_file = tmp_path / "churn_model.joblib"
    history_file = tmp_path / "training_history.json"
    store = TrainingHistoryStore(history_file)

    monkeypatch.setattr(main, "MODEL_PATH", model_file)
    monkeypatch.setattr(main, "history_store", store)
    monkeypatch.setattr(main, "clf_fitted", None)
    monkeypatch.setattr(main, "model_trained_at", None)
    monkeypatch.setattr(main, "model_metrics", None)

    return store, history_file


def test_health_without_model(isolated_storage):
    with TestClient(main.app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["is_model_available"] is False
    assert body["dataset_is_loaded"] is True


def test_health_after_train(isolated_storage):
    with TestClient(main.app) as client:
        trained = client.post(
            "/model/train",
            json={"model_type": "logreg", "hyperparameters": {}},
        )
        assert trained.status_code == 200
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["is_model_available"] is True
    assert body["dataset_is_loaded"] is True
