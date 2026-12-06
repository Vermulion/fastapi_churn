"""OpenAPI text and examples for POST /predict (/docs)."""

from schemas import (
    FEATURE_VECTOR_EXAMPLE,
    PREDICTION_LIST_EXAMPLE,
    PREDICTION_ONE_EXAMPLE,
)

PREDICT_SUMMARY = "Predict churn"

PREDICT_DESCRIPTION = (
    "Accepts one customer (`FeatureVectorChurn`) or a JSON array of customers. "
    "Returns the predicted class `churn` (0 = stayed, 1 = left) and "
    "class probabilities. Train first with POST /model/train."
)

PREDICT_OPENAPI_EXAMPLES = {
    "one": {
        "summary": "One customer",
        "description": "A single feature vector (no churn label).",
        "value": FEATURE_VECTOR_EXAMPLE,
    },
    "many": {
        "summary": "Several customers",
        "description": "A JSON array of feature vectors.",
        "value": [FEATURE_VECTOR_EXAMPLE, FEATURE_VECTOR_EXAMPLE],
    },
}

PREDICT_RESPONSES = {
    200: {
        "description": "Predicted churn class and class probabilities",
        "content": {
            "application/json": {
                "examples": {
                    "one": {
                        "summary": "One customer",
                        "value": PREDICTION_ONE_EXAMPLE,
                    },
                    "many": {
                        "summary": "Several customers",
                        "value": PREDICTION_LIST_EXAMPLE,
                    },
                }
            }
        },
    },
    503: {
        "description": "Model has not been trained yet",
        "content": {
            "application/json": {
                "example": {
                    "detail": (
                        "Model has not been trained yet. "
                        "Call POST /model/train first."
                    )
                }
            },
        },
    },
}
