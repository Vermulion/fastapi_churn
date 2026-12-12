import pytest
from fastapi.testclient import TestClient

import main
from history import TrainingHistoryStore

client = TestClient(main.app)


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


# --- 1. Unit tests of TrainingHistoryStore ---

def test_history_store_persistence_and_filtering(tmp_path):
    history_file = tmp_path / "history.json"
    store = TrainingHistoryStore(history_file)

    store.add_record(
        trained_at="2026-12-12T00:01:00+00:00",
        model_type="logreg",
        hyperparameters={"C": 1.0},
        metrics={"accuracy": 0.78, "f1": 0.50, "roc_auc": 0.80},
        dataset_rows=2000,
    )
    store.add_record(
        trained_at="2026-12-12T00:02:00+00:00",
        model_type="random_forest",
        hyperparameters={"n_estimators": 50},
        metrics={"accuracy": 0.82, "f1": 0.62, "roc_auc": 0.85},
        dataset_rows=2000,
    )
    store.add_record(
        trained_at="2026-12-12T00:03:00+00:00",
        model_type="logreg",
        hyperparameters={"C": 0.5},
        metrics={"accuracy": 0.79, "f1": 0.55, "roc_auc": 0.82},
        dataset_rows=2000,
    )

    # check that the history is saved in JSON and is correctly read by the new instance
    reloaded_store = TrainingHistoryStore(history_file)
    reloaded_store.load()
    assert len(reloaded_store.records) == 3

    # check reversed order limit
    recent = reloaded_store.get_recent(limit=2)
    assert len(recent) == 2
    assert recent[0].trained_at == "2026-12-12T00:03:00+00:00"
    assert recent[1].trained_at == "2026-12-12T00:02:00+00:00"

    # check filtration by model_type
    logreg_only = reloaded_store.get_recent(limit=10, model_type="logreg")
    assert len(logreg_only) == 2
    assert all(r.model_type == "logreg" for r in logreg_only)


def test_history_store_compare_leaderboard(tmp_path):
    store = TrainingHistoryStore(tmp_path / "history.json")
    store.add_record(
        trained_at="2026-12-12T00:01:00+00:00",
        model_type="logreg",
        hyperparameters={"C": 1.0},
        metrics={"accuracy": 0.78, "f1": 0.50, "roc_auc": 0.80},
    )
    store.add_record(
        trained_at="2026-12-12T00:02:00+00:00",
        model_type="random_forest",
        hyperparameters={"n_estimators": 100},
        metrics={"accuracy": 0.82, "f1": 0.65, "roc_auc": 0.86},
    )

    comparison = store.compare(metric="f1")
    assert comparison.target_metric == "f1"
    assert comparison.total_runs == 2
    assert comparison.best_run is not None
    assert comparison.best_run.model_type == "random_forest"
    assert comparison.leaderboard[0].delta_from_best == 0.0
    assert comparison.leaderboard[1].delta_from_best == pytest.approx(-0.15)


# --- 2. Integration tests of API endpoints---

def test_train_records_history_and_roc_auc(isolated_storage):
    _, history_file = isolated_storage

    res1 = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {"C": 1.0}},
    )
    assert res1.status_code == 200
    body1 = res1.json()
    assert "accuracy" in body1
    assert "f1" in body1
    assert isinstance(body1["roc_auc"], float)
    assert 0.0 <= body1["roc_auc"] <= 1.0

    res2 = client.post(
        "/model/train",
        json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 10}},
    )
    assert res2.status_code == 200
    assert history_file.exists()


def test_get_model_metrics_endpoint_and_filters(isolated_storage):

    empty_res = client.get("/model/metrics")
    assert empty_res.status_code == 200
    assert empty_res.json() == {"latest_metrics": None, "history": []}

    # Launch to different types of trains
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {}})
    client.post("/model/train", json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 10}})

    # Check the general output
    res_all = client.get("/model/metrics?limit=5")
    assert res_all.status_code == 200
    data_all = res_all.json()
    assert data_all["latest_metrics"]["training_config"]["model_type"] == "random_forest"
    assert len(data_all["history"]) == 2
    assert data_all["history"][0]["model_type"] == "random_forest"

    # Проверяем фильтр по model_type
    res_filtered = client.get("/model/metrics?model_type=logreg")
    assert res_filtered.status_code == 200
    history_filtered = res_filtered.json()["history"]
    assert len(history_filtered) == 1
    assert history_filtered[0]["model_type"] == "logreg"


def test_get_model_compare_endpoint(isolated_storage):
    # Empty history
    empty_cmp = client.get("/model/compare?metric=roc_auc")
    assert empty_cmp.status_code == 200
    assert empty_cmp.json()["best_run"] is None
    assert empty_cmp.json()["leaderboard"] == []

    # Teach two models
    client.post("/model/train", json={"model_type": "logreg", "hyperparameters": {"C": 1.0}})
    client.post("/model/train", json={"model_type": "random_forest", "hyperparameters": {"n_estimators": 15}})

    cmp_res = client.get("/model/compare?metric=roc_auc")
    assert cmp_res.status_code == 200
    cmp_body = cmp_res.json()
    assert cmp_body["target_metric"] == "roc_auc"
    assert cmp_body["total_runs"] == 2
    assert len(cmp_body["leaderboard"]) == 2
    assert cmp_body["leaderboard"][0]["delta_from_best"] == 0.0
    assert cmp_body["leaderboard"][1]["delta_from_best"] <= 0.0


def test_train_unknown_model_type_returns_structured_400(isolated_storage):
    response = client.post(
        "/model/train",
        json={"model_type": "xgboost", "hyperparameters": {}},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "INVALID_TRAINING_CONFIG"
    assert "xgboost" in body["message"]
    assert body["details"]["model_type"] == "xgboost"
    assert "detail" not in body


def test_train_bad_hyperparameter_returns_structured_400(isolated_storage):
    response = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {"n_estimators": 10}},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "INVALID_TRAINING_CONFIG"
    assert body["details"]["model_type"] == "logreg"
    assert body["details"]["hyperparameters"]["n_estimators"] == 10
    assert "detail" not in body


def test_openapi_docs_contain_train_examples():
    schema = client.get("/openapi.json").json()
    train_post = schema["paths"]["/model/train"]["post"]
    examples = train_post["requestBody"]["content"]["application/json"]["examples"]
    assert "logreg" in examples
    assert "random_forest" in examples

    error_example = train_post["responses"]["400"]["content"]["application/json"]["example"]
    assert error_example["code"] == "INVALID_TRAINING_CONFIG"
    assert error_example["message"]
    assert "model_type" in error_example["details"]
    assert "detail" not in error_example
