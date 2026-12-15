from pydantic import BaseModel, ConfigDict
from typing import Optional, Any

FEATURE_VECTOR_EXAMPLE = {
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

PREDICTION_ONE_EXAMPLE = {
    "churn": 1,
    "probabilities": {"0": 0.22, "1": 0.78},
}

PREDICTION_LIST_EXAMPLE = [
    PREDICTION_ONE_EXAMPLE,
    {"churn": 0, "probabilities": {"0": 0.81, "1": 0.19}},
]

TRAINING_CONFIG_RF_EXAMPLE = {
    "model_type": "random_forest",
    "hyperparameters": {"n_estimators": 200, "max_depth": 8, "class_weight": "balanced"},
}

TRAINING_CONFIG_LOGREG_EXAMPLE = {
    "model_type": "logreg",
    "hyperparameters": {"C": 1.0, "class_weight": "balanced"},
}

MODEL_METRICS_EXAMPLE = {
    "accuracy": 0.815,
    "f1": 0.642,
    "roc_auc": 0.851,
    "training_config": TRAINING_CONFIG_LOGREG_EXAMPLE,
}

TRAINING_HISTORY_RECORD_EXAMPLE = {
    "run_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "trained_at": "2026-12-11T20:15:00+00:00",
    "model_type": "random_forest",
    "hyperparameters": {"n_estimators": 200, "max_depth": 8, "class_weight": "balanced"},
    "metrics": {"accuracy": 0.815, "f1": 0.642, "roc_auc": 0.851},
    "dataset_rows": 2000,
}

MODEL_METRICS_HISTORY_EXAMPLE = {
    "latest_metrics": MODEL_METRICS_EXAMPLE,
    "history": [TRAINING_HISTORY_RECORD_EXAMPLE],
}

MODEL_COMPARISON_EXAMPLE = {
    "target_metric": "f1",
    "total_runs": 2,
    "best_run": TRAINING_HISTORY_RECORD_EXAMPLE,
    "leaderboard": [
        {
            **TRAINING_HISTORY_RECORD_EXAMPLE,
            "delta_from_best": 0.0,
        },
        {
            "run_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
            "trained_at": "2026-12-11T20:10:00+00:00",
            "model_type": "logreg",
            "hyperparameters": {"C": 1.0},
            "metrics": {"accuracy": 0.785, "f1": 0.560, "roc_auc": 0.812},
            "dataset_rows": 2000,
            "delta_from_best": -0.082,
        },
    ],
}


class FeatureVectorChurn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # Forbid excess features
        json_schema_extra={"examples": [FEATURE_VECTOR_EXAMPLE]},
    )

    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int

class DatasetRowChurn(FeatureVectorChurn):
    churn: int

class PredictionResponseChurn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [PREDICTION_ONE_EXAMPLE]},
    )

    churn: int
    probabilities: dict[str, float]

class TrainingConfigChurn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [TRAINING_CONFIG_LOGREG_EXAMPLE, TRAINING_CONFIG_RF_EXAMPLE]
        },
    )

    model_type: str
    hyperparameters: dict[str, Any]


class ModelMetrics(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [MODEL_METRICS_EXAMPLE]},
    )

    accuracy: float
    f1: float
    roc_auc: Optional[float] = None
    training_config: Optional[TrainingConfigChurn] = None

class ModelStatus(BaseModel):
    is_trained: bool
    trained_at: Optional[str] = None
    metrics: Optional[ModelMetrics] = None

class ErrorResponse(BaseModel):
    code: str
    message: str
    details: Optional[Any] = None

class TrainingHistoryRecord(BaseModel):
    run_id: str  # Unic ID (UUID or sequence number)
    trained_at: str  # UTC ISO timestamp
    model_type: str
    hyperparameters: dict[str, Any]
    metrics: dict[str, Optional[float]]  # {"accuracy": 0.81, "f1": 0.54, "roc_auc": 0.86}
    dataset_rows: Optional[int] = None 

class ModelMetricsHistoryResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [MODEL_METRICS_HISTORY_EXAMPLE]},
    )

    latest_metrics: Optional[ModelMetrics] = None
    history: list[TrainingHistoryRecord]

class RunComparisonItem(BaseModel):
    run_id: str
    trained_at: str
    model_type: str
    hyperparameters: dict[str, Any]
    metrics: dict[str, Optional[float]]
    delta_from_best: Optional[float] = None  # How much worse is the worst launch (0.0 for the leader)

class ModelComparisonResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [MODEL_COMPARISON_EXAMPLE]},
    )

    target_metric: str
    total_runs: int
    best_run: Optional[TrainingHistoryRecord] = None
    leaderboard: list[RunComparisonItem]

class ModelHealthCheckResponse(BaseModel):
    is_model_available: bool
    dataset_is_loaded: bool