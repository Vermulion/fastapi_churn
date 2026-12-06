from __future__ import annotations

from typing import Any
from fastapi import FastAPI, HTTPException
from sklearn.metrics import accuracy_score, f1_score
from contextlib import asynccontextmanager
from typing import Any, Union
import pandas as pd


from model import train
from schemas import FeatureVectorChurn, DatasetRowChurn, PredictionResponseChurn
from dataset import ChurnDataset
from model import (
    MODEL_PATH,
    save_churn_model,
    train,
    try_load_churn_model,
    predict_churn,
)


# keep a fitted pipeline for a later /predict step (does not change /predict today)
clf_fitted = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global clf_fitted
    clf_fitted = try_load_churn_model(MODEL_PATH)
    yield

app = FastAPI(lifespan=lifespan)
dataset = ChurnDataset()

def require_dataset() -> ChurnDataset:
    global dataset
    if dataset is None:
        raise HTTPException(status_code=400, detail="Dataset is not loaded yet")
    if not dataset.is_ready():
        raise HTTPException(status_code=400, detail="Dataset is not ready")
    return dataset

def require_model():
    if clf_fitted is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return clf_fitted

def _to_feature_frame(features: Union[FeatureVectorChurn, list[FeatureVectorChurn]]):
    items = features if isinstance(features, list) else [features]
    return pd.DataFrame([item.model_dump() for item in items]), not isinstance(features, list)

def _predictions_from_model(clf, X):
    y_hat, proba = predict_churn(clf, X)
    class_labels = [str(int(c)) for c in clf.classes_]
    out = []
    for i in range(len(y_hat)):
        out.append(
            PredictionResponseChurn(
                churn=int(y_hat[i]),
                probabilities={
                    class_labels[j]: float(proba[i, j]) for j in range(len(class_labels))
                },
            )
        )
    return out

@app.get("/")
def ml_churn_service_health_check():
    return {"message": "ml churn service is running"}

@app.post("/predict")
def predict(
    features: Union[FeatureVectorChurn, list[FeatureVectorChurn]],
) -> Union[PredictionResponseChurn, list[PredictionResponseChurn]]:
    clf = require_model()
    X, single = _to_feature_frame(features)
    rows = _predictions_from_model(clf, X)
    return rows[0] if single else rows
    

@app.get("/dataset/preview")
def dataset_preview(top: int = 5) -> list[DatasetRowChurn]:
    return dataset.rows[:top]

@app.get("/dataset/info")
def dataset_info() -> dict[str, Any]:
    return dataset.info()

@app.get("/dataset/split-info")
def dataset_split_info() -> dict[str, Any]:
    return dataset.split_info()

@app.post("/model/train")
def train_model() -> dict[str, Any]:
    global clf_fitted
    ds = require_dataset()
    clf, X_test, y_test = train(ds)
    clf_fitted = clf
    save_churn_model(clf, MODEL_PATH)
    y_pred = clf.predict(X_test)  # raw X_test; Pipeline transforms inside
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }