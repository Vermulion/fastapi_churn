from __future__ import annotations

import logging
import sys
from typing import Annotated, Any, Optional
from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import Field
from sklearn.metrics import accuracy_score, f1_score
from contextlib import asynccontextmanager
from typing import Any, Union
from datetime import datetime, timezone
import pandas as pd


from exceptions import PredictionFailed, register_exception_handlers
from history import MetricName, TrainingHistoryStore
from model import evaluate_churn_model, train, load_churn_metadata
from model_docs import COMPARE_DESCRIPTION, COMPARE_RESPONSES, COMPARE_SUMMARY, METRICS_DESCRIPTION, METRICS_RESPONSES, METRICS_SUMMARY, TRAIN_DESCRIPTION, TRAIN_OPENAPI_EXAMPLES, TRAIN_RESPONSES, TRAIN_SUMMARY
from predict_docs import (
    PREDICT_DESCRIPTION,
    PREDICT_OPENAPI_EXAMPLES,
    PREDICT_RESPONSES,
    PREDICT_SUMMARY,
)
from schemas import (
    FeatureVectorChurn,
    DatasetRowChurn,
    ModelComparisonResponse,
    ModelHealthCheckResponse,
    ModelMetrics,
    PredictionResponseChurn,
    ModelStatus,
    TrainingConfigChurn,
    ModelMetricsHistoryResponse,
    ModelComparisonResponse
)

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
model_trained_at = None
model_metrics = None
history_store = TrainingHistoryStore()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global clf_fitted, model_trained_at, model_metrics
    clf_fitted = try_load_churn_model(MODEL_PATH)
    meta = load_churn_metadata(MODEL_PATH)
    if meta is not None:
        model_trained_at = meta.get("trained_at")
        model_metrics = meta.get("metrics")
    else:
        model_trained_at = None
        model_metrics = None
        
    # load the training history when the service starts
    history_store.load()
    if clf_fitted is None:
        logger.info("no model loaded")
    else:
        logger.info("model loaded")
    yield

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

app = FastAPI(lifespan=lifespan)
register_exception_handlers(app)
logger = logging.getLogger("churn")
configure_logging()
dataset = ChurnDataset()

def require_dataset() -> ChurnDataset:
    global dataset
    if dataset is None:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "DATASET_NOT_LOADED",
                "message": "Dataset is not loaded yet",
                "details": {"endpoint": "/dataset/load"},  # укажите ваш эндпоинт загрузки
            },
        )
    if not dataset.is_ready():
        raise HTTPException(
            status_code=400,
            detail={
                "code": "EMPTY_DATASET",
                "message": "Dataset is empty or not ready for training",
                "details": None,
            },
        )
    return dataset

def require_model():
    if clf_fitted is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_NOT_TRAINED",
                "message": "Model has not been trained yet. Call POST /model/train first.",
                "details": {"endpoint": "/model/train"},
            },
        )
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

@app.post(
    "/predict",
    summary=PREDICT_SUMMARY,
    description=PREDICT_DESCRIPTION,
    responses=PREDICT_RESPONSES,
)
def predict(
    features: Union[
        FeatureVectorChurn,
        Annotated[list[FeatureVectorChurn], Field(min_length=1)], # Запрещаем пустой список []
    ] = Body(
        openapi_examples=PREDICT_OPENAPI_EXAMPLES,
    ),
) -> Union[PredictionResponseChurn, list[PredictionResponseChurn]]:
    clf = require_model()
    try:
        X, single = _to_feature_frame(features)
        rows = _predictions_from_model(clf, X)
    except (ValueError, KeyError) as exc:
        raise PredictionFailed(str(exc)) from exc
    logger.info("predict rows=%s", len(rows))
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

@app.post(
    "/model/train",
    summary=TRAIN_SUMMARY,
    description=TRAIN_DESCRIPTION,
    responses=TRAIN_RESPONSES,
)

def train_model(
    config: TrainingConfigChurn = Body(openapi_examples=TRAIN_OPENAPI_EXAMPLES),
    ) -> dict[str, Any]:
    global clf_fitted, model_trained_at, model_metrics
    ds = require_dataset()

    try:
        clf, X_test, y_test = train(ds, config.model_type, config.hyperparameters)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_TRAINING_CONFIG",
                "message": str(exc),
                "details": config.model_dump(),
            },
        ) from exc

    # 1. Compute metrics in model.py
    metrics_values = evaluate_churn_model(clf, X_test, y_test)
    
    logger.info(
        "model trained model_type=%s f1=%s",
        config.model_type,
        metrics_values.get("f1"),
    )
    # 2. Update model state
    clf_fitted = clf
    model_trained_at = datetime.now(timezone.utc).isoformat()
    model_metrics = {
        **metrics_values,
        "training_config": config.model_dump(),
    }

    # 3. Safe model artifacts to JSON
    save_churn_model(
        clf,
        MODEL_PATH,
        metadata={"trained_at": model_trained_at, "metrics": model_metrics},
    )

    # 4. Write an entry to the learning history
    history_store.add_record(
        trained_at=model_trained_at,
        model_type=config.model_type,
        hyperparameters=config.hyperparameters,
        metrics=metrics_values,
        dataset_rows=len(ds.df) if hasattr(ds, "df") else None,
    )

    return model_metrics


@app.get("/model/status")
def model_status() -> ModelStatus:
    return ModelStatus(
        is_trained=clf_fitted is not None,
        trained_at=model_trained_at,
        metrics=model_metrics,
    )

@app.get("/model/schema")
def get_model_schema() -> dict[str, Any]:
    return FeatureVectorChurn.model_json_schema()

@app.get(
    "/model/metrics",
    response_model=ModelMetricsHistoryResponse,
    summary=METRICS_SUMMARY,
    description=METRICS_DESCRIPTION,
    responses=METRICS_RESPONSES,
)

def get_model_metrics(
    limit: int = Query(default=3, ge=1, le=100, description="How many of the latest records to return"),
    model_type: Optional[str] = Query(default=None, description="Filter by model type (e.g., logreg or random_forest)"),
) -> ModelMetricsHistoryResponse:
    recent_records = history_store.get_recent(limit=limit, model_type=model_type)
    return ModelMetricsHistoryResponse(
        latest_metrics=model_metrics,
        history=recent_records,
    )

@app.get(
    "/model/compare",
    response_model=ModelComparisonResponse,
    summary=COMPARE_SUMMARY,
    description=COMPARE_DESCRIPTION,
    responses=COMPARE_RESPONSES,
)
def compare_models(
    metric: MetricName = Query(default="f1", description="Metric for comparing congurations"),
    model_type: Optional[str] = Query(default=None, description="Filter be type of the model"),
    limit: int = Query(default=10, ge=1, le=100),
) -> ModelComparisonResponse:
    return history_store.compare(metric=metric, model_type=model_type, limit=limit)

@app.get("/health")
def health_check() -> ModelHealthCheckResponse:
    return ModelHealthCheckResponse(
        is_model_available=clf_fitted is not None,
        dataset_is_loaded=dataset is not None and dataset.is_ready(),
    )