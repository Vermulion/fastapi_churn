from schemas import (
    TRAINING_CONFIG_LOGREG_EXAMPLE,
    TRAINING_CONFIG_RF_EXAMPLE,
    ErrorResponse,
    MODEL_COMPARISON_EXAMPLE,
    MODEL_METRICS_EXAMPLE,
    MODEL_METRICS_HISTORY_EXAMPLE,
)

# --- POST /model/train ---

TRAIN_SUMMARY = "Train churn classification pipeline"

TRAIN_DESCRIPTION = (
    "Fits the preprocessing and classification pipeline (`logreg` or `random_forest`) "
    "on the loaded dataset, evaluates test metrics (`accuracy`, `f1`, `roc_auc`), "
    "persists the model artifact to disk, and appends a run record to training history."
)

TRAIN_RESPONSES = {
    200: {
        "description": "Model trained and saved successfully.",
        "content": {"application/json": {"example": MODEL_METRICS_EXAMPLE}},
    },
    400: {
        "model": ErrorResponse,
        "description": "Dataset is empty/not loaded or training config/hyperparameters are invalid.",
        "content": {
            "application/json": {
                "example": {
                    "code": "INVALID_TRAINING_CONFIG",
                    "message": "Unsupported model_type: xgboost",
                    "details": {"model_type": "xgboost", "hyperparameters": {}},
                }
            }
        },
    },
}

# --- GET /model/metrics ---

METRICS_SUMMARY = "Get latest model metrics and training history"

METRICS_DESCRIPTION = (
    "Returns test metrics from the most recent training run alongside a reverse-chronological "
    "list of past training runs. Supports filtering by `model_type` and limiting results via `limit`."
)

METRICS_RESPONSES = {
    200: {
        "description": "Latest metrics and filtered run history.",
        "content": {"application/json": {"example": MODEL_METRICS_HISTORY_EXAMPLE}},
    },
}

# --- GET /model/compare ---

COMPARE_SUMMARY = "Compare trained model configurations"

COMPARE_DESCRIPTION = (
    "Ranks recorded training runs by the chosen target metric (`f1`, `roc_auc`, or `accuracy`), "
    "identifies the best configuration, and calculates `delta_from_best` for each run."
)

COMPARE_RESPONSES = {
    200: {
        "description": "Leaderboard of training runs sorted from best to worst.",
        "content": {"application/json": {"example": MODEL_COMPARISON_EXAMPLE}},
    },
}

TRAIN_OPENAPI_EXAMPLES = {
    "logreg": {
        "summary": "Logistic Regression (baseline)",
        "description": "Fast linear baseline with balanced class weights.",
        "value": TRAINING_CONFIG_LOGREG_EXAMPLE,
    },
    "random_forest": {
        "summary": "Random Forest (tree ensemble)",
        "description": "Non-linear ensemble with controlled tree depth.",
        "value": TRAINING_CONFIG_RF_EXAMPLE,
    },
}