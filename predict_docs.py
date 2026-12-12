"""OpenAPI text and examples for POST /predict (/docs)."""

from schemas import (
    FEATURE_VECTOR_EXAMPLE,
    PREDICTION_LIST_EXAMPLE,
    PREDICTION_ONE_EXAMPLE,
    ErrorResponse,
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
    422: {
        "model": ErrorResponse,
        "description": "Wrong types, an unknown feature, or an empty list.",
        "content": {
            "application/json": {
                "examples": {
                    "extra_field": {
                        "summary": "Unknown feature",
                        "value": {
                            "code": "VALIDATION_ERROR",
                            "message": "Invalid input data",
                            "details": [
                                {
                                    "field": "loyalty_score",
                                    "issue": "Extra inputs are not permitted",
                                    "type": "extra_forbidden",
                                }
                            ],
                        },
                    },
                    "empty_list": {
                        "summary": "Empty batch",
                        "value": {
                            "code": "VALIDATION_ERROR",
                            "message": "Invalid input data",
                            "details": [
                                {
                                    "field": "",
                                    "issue": "List should have at least 1 item after validation, not 0",
                                    "type": "too_short",
                                }
                            ],
                        },
                    },
                }
            }
        },
    },
    400: {
        "model": ErrorResponse,
        "description": "The pipeline could not score this batch.",
        "content": {
            "application/json": {
                "example": {
                    "code": "PREDICTION_FAILED",
                    "message": "Feature columns do not match the trained pipeline",
                    "details": None,
                }
            }
        },
    },
    503: {
        "model": ErrorResponse,
        "description": "Model has not been trained yet",
        "content": {
            "application/json": {
                "example": {
                    "code": "MODEL_NOT_TRAINED",
                    "message": "Model has not been trained yet. Call POST /model/train first.",
                    "details": {"endpoint": "/model/train"},
                }
            }
        },
    },
}
