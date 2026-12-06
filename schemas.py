from pydantic import BaseModel
from typing import Optional


class FeatureVectorChurn(BaseModel):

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
    churn: int
    probabilities: dict[str, float]

class ModelMetrics(BaseModel):
    accuracy: float
    f1: float
    
class ModelStatus(BaseModel):
    is_trained: bool
    trained_at: Optional[str] = None
    metrics: Optional[ModelMetrics] = None