from __future__ import annotations
from typing import Optional

from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path

import joblib
import json

MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_model.joblib"

def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

def fit_preprocessor(X_train, num_cols, cat_cols):
    preprocess = build_preprocessor(num_cols, cat_cols)
    preprocess.fit(X_train)
    return preprocess

def build_estimator(model_type: str, hyperparameters: dict | None = None):
    params = {} if hyperparameters is None else dict(hyperparameters)
    if model_type == "logreg":
        params = {"max_iter": 1000, **params}
        return LogisticRegression(**params)
    if model_type == "random_forest":
        params = {"random_state": 42, **params}
        return RandomForestClassifier(**params)
    raise ValueError(f"Unsupported model_type: {model_type}")

def build_model_pipeline(
    num_cols,
    cat_cols,
    model_type: str = "logreg",
    hyperparameters: dict | None = None,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(num_cols, cat_cols)),
            ("model", build_estimator(model_type, hyperparameters)),
        ]
    )

def train_churn_model(
    X_train,
    y_train,
    num_cols,
    cat_cols,
    model_type: str = "logreg",
    hyperparameters: dict | None = None,
) -> Pipeline:
    clf = build_model_pipeline(num_cols, cat_cols, model_type, hyperparameters)
    clf.fit(X_train, y_train)
    return clf

def train(dataset, model_type: str = "logreg", hyperparameters: dict | None = None):
    X_train, X_test, y_train, y_test, num_cols, cat_cols = dataset.split()
    clf = train_churn_model(
        X_train, y_train, num_cols, cat_cols, model_type, hyperparameters
    )
    return clf, X_test, y_test

def save_churn_model(model, filepath: Path | str = MODEL_PATH, metadata: dict | None = None) -> None:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath, compress=3)
    if metadata is not None:
        metadata_path(filepath).write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

def load_churn_model(filepath: Path | str = MODEL_PATH):
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Model was not found in the path: {filepath}")
    return joblib.load(filepath)

def try_load_churn_model(filepath: Path | str = MODEL_PATH):
    filepath = Path(filepath)
    if not filepath.exists():
        return None
    return load_churn_model(filepath)

def load_churn_metadata(filepath: Path | str = MODEL_PATH):
    path = metadata_path(filepath)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

def predict_churn(clf, X):
    y_hat = clf.predict(X)
    proba = clf.predict_proba(X)
    return y_hat, proba

def metadata_path(filepath: Path | str = MODEL_PATH) -> Path:
    return Path(filepath).with_suffix(".meta.json")
    # models/churn_model.joblib → models/churn_model.meta.json

def evaluate_churn_model(clf, X_test, y_test) -> dict[str, Optional[float]]:
    y_pred = clf.predict(X_test)
    
    roc_auc: Optional[float] = None
    if hasattr(clf, "predict_proba") and len(set(y_test)) > 1:
        y_proba = clf.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_proba))

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": roc_auc,
    }
