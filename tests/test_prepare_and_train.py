"""Unit tests for CSV prep and training, plus one TestClient flow.

These call dataset.py and model.py directly. The last test is the only one
that goes through HTTP: read the CSV, POST /model/train, GET /model/status,
POST /predict.
"""

import pytest
from fastapi.testclient import TestClient

import main
from dataset import ChurnDataset, load_dataframe, prepare_data, to_records, to_rows
from history import TrainingHistoryStore
from model import evaluate_churn_model, predict_churn, train

client = TestClient(main.app)

ONE_CUSTOMER = {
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


def test_load_dataframe_reads_churn_csv():
    df = load_dataframe()
    assert len(df) == 2000
    assert "churn" in df.columns
    assert set(df["churn"]).issubset({0, 1})


def test_load_dataframe_missing_file_is_empty(tmp_path):
    assert load_dataframe(tmp_path / "missing.csv").empty


def test_to_records_and_rows_follow_the_csv():
    df = load_dataframe()
    records = to_records(df)
    rows = to_rows(df)
    assert len(records) == len(rows) == 2000
    assert rows[0].churn == int(records[0]["churn"])
    assert rows[0].region == records[0]["region"]


def test_prepare_fills_missing_numeric_and_categorical_values():
    df = load_dataframe().head(8).copy()
    df.loc[df.index[0], "monthly_fee"] = float("nan")
    df.loc[df.index[1], "region"] = None
    expected_fee = df["monthly_fee"].median()
    expected_region = df["region"].mode().iloc[0]

    X, y, num_cols, cat_cols = prepare_data(df)

    assert len(y) == len(X) == 8
    assert "monthly_fee" in num_cols
    assert "region" in cat_cols
    assert X["monthly_fee"].isna().sum() == 0
    assert X["region"].isna().sum() == 0
    assert X.loc[df.index[0], "monthly_fee"] == expected_fee
    assert X.loc[df.index[1], "region"] == expected_region


@pytest.fixture(scope="module")
def logreg_holdout():
    clf, X_test, y_test = train(ChurnDataset())
    return clf, X_test, y_test


def test_train_and_predict_churn_on_the_holdout(logreg_holdout):
    clf, X_test, y_test = logreg_holdout
    assert len(X_test) == len(y_test) == 400
    y_hat, proba = predict_churn(clf, X_test)
    assert len(y_hat) == 400
    assert proba.shape == (400, 2)
    assert set(int(v) for v in y_hat).issubset({0, 1})


def test_evaluate_churn_model_returns_scores(logreg_holdout):
    clf, X_test, y_test = logreg_holdout
    metrics = evaluate_churn_model(clf, X_test, y_test)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert metrics["roc_auc"] is not None
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_train_random_forest_fits_and_predicts():
    clf, X_test, y_test = train(
        ChurnDataset(),
        "random_forest",
        {"n_estimators": 10, "max_depth": 3},
    )
    y_hat, proba = predict_churn(clf, X_test.iloc[:5])
    assert len(y_hat) == 5
    assert proba.shape == (5, 2)
    assert len(y_test) == 400


def test_csv_train_status_and_predict(tmp_path, monkeypatch):
    dataset = ChurnDataset()
    assert dataset.path.name == "churn_dataset.csv"
    assert dataset.is_ready() is True
    assert len(dataset.df) == 2000

    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "churn_model.joblib")
    monkeypatch.setattr(
        main, "history_store", TrainingHistoryStore(tmp_path / "history.json")
    )

    trained = client.post(
        "/model/train",
        json={"model_type": "logreg", "hyperparameters": {}},
    )
    assert trained.status_code == 200
    train_body = trained.json()
    assert 0.0 <= train_body["accuracy"] <= 1.0

    status = client.get("/model/status")
    assert status.status_code == 200
    status_body = status.json()
    assert status_body["is_trained"] is True
    assert status_body["metrics"]["accuracy"] == train_body["accuracy"]
    assert status_body["metrics"]["f1"] == train_body["f1"]

    predicted = client.post("/predict", json=ONE_CUSTOMER)
    assert predicted.status_code == 200
    body = predicted.json()
    assert body["churn"] in (0, 1)
    assert set(body["probabilities"]) == {"0", "1"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6
