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
    model_type: str
    hyperparameters: dict[str, Any]


class ModelMetrics(BaseModel):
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
    target_metric: str
    total_runs: int
    best_run: Optional[TrainingHistoryRecord] = None
    leaderboard: list[RunComparisonItem]
