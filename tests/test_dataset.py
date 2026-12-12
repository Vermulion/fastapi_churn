from __future__ import annotations
from model import train_churn_model
import main
from model import (
    load_churn_model, 
    save_churn_model,
    train_churn_model,
    try_load_churn_model,
)

from dataset import ChurnDataset

from dataset import (
    CAT_COLS,
    NUM_COLS,
    ChurnDataset,
    check_churn_split,
    prepare_data,
)
import json
import sys
import time

# region agent log
_log_path = "/Users/user/Documents/ML/HW/HW_3/fast_api/.cursor/debug-507622.log"
try:
    import httpx  # noqa: F401

    _httpx_ok, _httpx_err = True, None
except Exception as _e:
    _httpx_ok, _httpx_err = False, type(_e).__name__ + ": " + str(_e)
_payload = {
    "sessionId": "507622",
    "runId": "pre-fix",
    "hypothesisId": "C",
    "location": "tests/test_dataset.py:import",
    "message": "pytest import environment",
    "data": {
        "executable": sys.executable,
        "httpx_ok": _httpx_ok,
        "httpx_err": _httpx_err,
        "cwd_in_path": any(
            p.endswith("fast_api") or p == "" or p == "."
            for p in sys.path
        ),
        "sys_path_head": sys.path[:5],
    },
    "timestamp": int(time.time() * 1000),
}
with open(_log_path, "a") as _f:
    _f.write(json.dumps(_payload) + "\n")
# endregion

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_prepare_drops_churn_and_splits_column_types():
    X, y, num_cols, cat_cols = prepare_data(ChurnDataset().df)

    assert "churn" not in X.columns
    assert len(y) == len(X)
    assert set(num_cols) == set(NUM_COLS)
    assert set(cat_cols) == set(CAT_COLS)
    assert "autopay_enabled" in cat_cols
    assert "autopay_enabled" not in num_cols


def test_split_sizes_and_alignment():
    X_train, X_test, y_train, y_test, num_cols, cat_cols = ChurnDataset().split()

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == 2000
    assert len(X_test) == 400  # test_size=0.2


def test_churn_shares_are_close_in_train_and_test():
    X_train, X_test, y_train, y_test, _, _ = ChurnDataset().split()
    info = check_churn_split(y_train, y_test)

    train_churn = info["train"]["shares"][1]
    test_churn = info["test"]["shares"][1]
    assert abs(train_churn - test_churn) < 0.05


def test_split_info_endpoint():
    response = client.get("/dataset/split-info")
    assert response.status_code == 200
    body = response.json()
    assert body["train_size"] == 1600
    assert body["test_size"] == 400
    assert "churn_split" in body
    assert body["churn_split"]["train"]["counts"]["0"] + body[
        "churn_split"
    ]["train"]["counts"]["1"] == 1600
    
def test_preprocess_shapes():
    X_train_p, X_test_p, y_train, y_test, preprocess = ChurnDataset().preprocess()
    assert X_train_p.shape[0] == 1600
    assert X_test_p.shape[0] == 400
    assert X_train_p.shape[0] == len(y_train)
    assert X_test_p.shape[0] == len(y_test)
    assert X_train_p.shape[1] == X_test_p.shape[1]
    assert X_train_p.shape[1] > len(NUM_COLS) + len(CAT_COLS)

def test_train_churn_model_returns_fitted_pipeline():
    X_train, X_test, y_train, y_test, num_cols, cat_cols = ChurnDataset().split()
    clf = train_churn_model(X_train, y_train, num_cols, cat_cols)
    y_pred = clf.predict(X_test)
    assert len(y_pred) == len(y_test)
    assert set(y_pred).issubset({0, 1})

def test_model_train_endpoint_returns_accuracy_and_f1(tmp_path, monkeypatch):
    path = tmp_path / "churn_model.joblib"
    monkeypatch.setattr(main, "MODEL_PATH", path)

    response = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {}},
    )
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["accuracy"] <= 1.0
    assert 0.0 <= body["f1"] <= 1.0
    assert path.exists()

HEADER = (
    "monthly_fee,usage_hours,support_requests,account_age_months,"
    "failed_pafyments,region,device_type,payment_method,autopay_enabled,churn\n"
)

def test_train_empty_csv_returns_400(tmp_path, monkeypatch):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(HEADER)
    monkeypatch.setattr(main, "dataset", ChurnDataset(empty_csv))

    response = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {}},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "EMPTY_DATASET"
    assert "not ready" in body["message"].lower() or "empty" in body["message"].lower()


def test_missing_csv_is_not_ready(tmp_path):
    ds = ChurnDataset(tmp_path / "no_file.csv")
    assert ds.df.empty
    assert ds.is_ready() is False

def test_save_and_load_churn_model_roundtrip(tmp_path):
    X_train, X_test, y_train, y_test, num_cols, cat_cols = ChurnDataset().split()
    clf = train_churn_model(X_train, y_train, num_cols, cat_cols)
    path = tmp_path / "churn.joblib"

    save_churn_model(clf, path)
    loaded = load_churn_model(path)

    assert path.exists()
    y_orig = clf.predict(X_test)
    y_loaded = loaded.predict(X_test)
    assert list(y_orig) == list(y_loaded)

def test_try_load_churn_model_missing_returns_none(tmp_path):
    assert try_load_churn_model(tmp_path / "missing.joblib") is None


def test_try_load_churn_model_reads_saved_pipeline(tmp_path):
    X_train, X_test, y_train, y_test, num_cols, cat_cols = ChurnDataset().split()
    clf = train_churn_model(X_train, y_train, num_cols, cat_cols)
    path = tmp_path / "churn_model.joblib"
    save_churn_model(clf, path)

    loaded = try_load_churn_model(path)
    assert loaded is not None
    assert list(loaded.predict(X_test)) == list(clf.predict(X_test))

def test_startup_loads_model_into_clf_fitted(tmp_path, monkeypatch):
    X_train, X_test, y_train, y_test, num_cols, cat_cols = ChurnDataset().split()
    clf = train_churn_model(X_train, y_train, num_cols, cat_cols)
    path = tmp_path / "churn_model.joblib"
    save_churn_model(clf, path)
    monkeypatch.setattr(main, "MODEL_PATH", path)
    main.clf_fitted = None

    with TestClient(main.app) as c:
        assert main.clf_fitted is not None
        assert hasattr(main.clf_fitted, "predict")

def test_model_status_before_and_after_train(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "churn_model.joblib")
    monkeypatch.setattr(main, "clf_fitted", None)
    monkeypatch.setattr(main, "model_trained_at", None)
    monkeypatch.setattr(main, "model_metrics", None)

    before = client.get("/model/status")
    assert before.status_code == 200
    assert before.json()["is_trained"] is False
    assert before.json()["trained_at"] is None
    assert before.json()["metrics"] is None

    trained = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {}},
    )
    assert trained.status_code == 200

    after = client.get("/model/status")
    body = after.json()
    assert after.status_code == 200
    assert body["is_trained"] is True
    assert body["trained_at"] is not None
    assert body["metrics"]["accuracy"] == trained.json()["accuracy"]
    assert body["metrics"]["f1"] == trained.json()["f1"]

def test_status_survives_reload_via_metadata(tmp_path, monkeypatch):
    path = tmp_path / "churn_model.joblib"
    monkeypatch.setattr(main, "MODEL_PATH", path)

    train_resp = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {}},
    )
    assert train_resp.status_code == 200
    assert path.exists()
    assert path.with_suffix(".meta.json").exists()

    main.clf_fitted = None
    main.model_trained_at = None
    main.model_metrics = None

    with TestClient(main.app) as c:
        body = c.get("/model/status").json()
        assert body["is_trained"] is True
        assert body["trained_at"] is not None
        assert body["metrics"]["accuracy"] == train_resp.json()["accuracy"]
        assert body["metrics"]["f1"] == train_resp.json()["f1"]

def test_predict_one_and_list_return_churn_and_proba(tmp_path, monkeypatch):
    path = tmp_path / "churn_model.joblib"
    monkeypatch.setattr(main, "MODEL_PATH", path)
    train_resp = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {}},
    )
    assert train_resp.status_code == 200

    body = {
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
    one = client.post("/predict", json=body)
    assert one.status_code == 200
    data = one.json()
    assert data["churn"] in (0, 1)
    assert set(data["probabilities"]) == {"0", "1"}
    assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-6

    many = client.post("/predict", json=[body, body])
    assert many.status_code == 200
    assert isinstance(many.json(), list)
    assert len(many.json()) == 2


def test_predict_without_model_returns_503(monkeypatch):
    monkeypatch.setattr(main, "clf_fitted", None)
    response = client.post(
        "/predict",
        json={
            "monthly_fee": 9.99,
            "usage_hours": 1.0,
            "support_requests": 0,
            "account_age_months": 1,
            "failed_payments": 0,
            "region": "america",
            "device_type": "desktop",
            "payment_method": "card",
            "autopay_enabled": 0,
        },
    )
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "MODEL_NOT_TRAINED"
    assert "not been trained" in body["message"].lower()

def test_predict_pipeline_error_returns_structured_400(monkeypatch):
    monkeypatch.setattr(main, "clf_fitted", object())

    def boom(clf, X):
        raise ValueError("feature names mismatch")

    monkeypatch.setattr(main, "predict_churn", boom)
    response = client.post(
        "/predict",
        json={
            "monthly_fee": 9.99,
            "usage_hours": 1.0,
            "support_requests": 0,
            "account_age_months": 1,
            "failed_payments": 0,
            "region": "america",
            "device_type": "desktop",
            "payment_method": "card",
            "autopay_enabled": 0,
        },
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "PREDICTION_FAILED"
    assert body["message"] == "feature names mismatch"
    assert body["details"] is None
    assert "detail" not in body


def test_predict_keyerror_returns_structured_400(monkeypatch):
    monkeypatch.setattr(main, "clf_fitted", object())

    def boom(clf, X):
        raise KeyError("monthly_fee")

    monkeypatch.setattr(main, "predict_churn", boom)
    response = client.post(
        "/predict",
        json={
            "monthly_fee": 9.99,
            "usage_hours": 1.0,
            "support_requests": 0,
            "account_age_months": 1,
            "failed_payments": 0,
            "region": "america",
            "device_type": "desktop",
            "payment_method": "card",
            "autopay_enabled": 0,
        },
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "PREDICTION_FAILED"
    assert "monthly_fee" in body["message"]
    assert "detail" not in body


def test_predict_rejects_unknown_feature(monkeypatch):
    monkeypatch.setattr(main, "clf_fitted", object())
    response = client.post(
        "/predict",
        json={
            "monthly_fee": 9.99,
            "usage_hours": 1.0,
            "support_requests": 0,
            "account_age_months": 1,
            "failed_payments": 0,
            "region": "america",
            "device_type": "desktop",
            "payment_method": "card",
            "autopay_enabled": 0,
            "loyalty_score": 1,
        },
    )
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "VALIDATION_ERROR"
    assert body["message"] == "Invalid input data"
    assert any(item["type"] == "extra_forbidden" for item in body["details"])
    assert "detail" not in body


def test_predict_rejects_empty_list():
    response = client.post("/predict", json=[])
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "VALIDATION_ERROR"
    assert isinstance(body["details"], list)
    assert body["details"]
    assert "detail" not in body


def test_model_schema_forbids_extra_features():
    schema = client.get("/model/schema").json()
    assert schema["additionalProperties"] is False
    assert "monthly_fee" in schema["properties"]
    assert "churn" not in schema["properties"]


def test_predict_openapi_includes_request_and_response_examples():
    spec = client.get("/openapi.json").json()
    predict = spec["paths"]["/predict"]["post"]
    request_examples = predict["requestBody"]["content"]["application/json"][
        "examples"
    ]
    assert "one" in request_examples
    assert "many" in request_examples
    assert request_examples["one"]["value"]["monthly_fee"] == 9.99
    assert isinstance(request_examples["many"]["value"], list)

    response_examples = predict["responses"]["200"]["content"]["application/json"][
        "examples"
    ]
    assert response_examples["one"]["value"]["churn"] in (0, 1)
    assert "probabilities" in response_examples["one"]["value"]
    assert isinstance(response_examples["many"]["value"], list)

    example_503 = predict["responses"]["503"]["content"]["application/json"]["example"]
    assert example_503["code"] == "MODEL_NOT_TRAINED"
    assert "/model/train" in example_503["message"]
    assert "detail" not in example_503

    example_400 = predict["responses"]["400"]["content"]["application/json"]["example"]
    assert example_400["code"] == "PREDICTION_FAILED"
    assert example_400["message"]
    assert "detail" not in example_400

    examples_422 = predict["responses"]["422"]["content"]["application/json"]["examples"]
    assert examples_422["extra_field"]["value"]["code"] == "VALIDATION_ERROR"
    assert examples_422["empty_list"]["value"]["code"] == "VALIDATION_ERROR"
    assert "detail" not in examples_422["extra_field"]["value"]

import pytest
from pydantic import ValidationError

from schemas import TrainingConfigChurn


def test_training_config_holds_model_type_and_hyperparameters():
    cfg = TrainingConfigChurn(
        model_type="random_forest",
        hyperparameters={"n_estimators": 100, "max_depth": 5},
    )
    assert cfg.model_type == "random_forest"
    assert cfg.hyperparameters["n_estimators"] == 100


def test_training_config_rejects_a_missing_field():
    with pytest.raises(ValidationError):
        TrainingConfigChurn(model_type="logreg")