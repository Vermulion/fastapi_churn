# AGENTS.md

Short context for coding agents. Do not duplicate `.cursor/rules/student-workflow.mdc`.

## What this is

Python **FastAPI** service for **customer churn** (homework). Dataset: `data/churn_dataset.csv`. GitHub repo name: `fastapi_churn`.

## Stack

- Python 3.9 (venv `.venv/`). Do not run Uvicorn from Conda `(base)` (no FastAPI there).
- FastAPI 0.128.x, Uvicorn 0.39.x, pandas 2.3.x, scikit-learn 1.6.x, Pydantic v2 (via FastAPI)
- pytest 8.x, httpx 0.28.x (in `requirements.txt`)
- joblib (via scikit-learn; persist fitted `Pipeline`)
- Run: `uvicorn main:app --reload` → `http://127.0.0.1:8000` (`/docs`)
- Tests: `pytest`

## Layout

```
main.py                      # FastAPI app; ChurnDataset at import; clf_fitted + history via lifespan
exceptions.py                # ErrorResponse handlers: HTTPException, RequestValidationError, PredictionFailed
model.py                     # Pipeline, train, evaluate, MODEL_PATH, save/load/try_load, metadata sidecar
history.py                   # TrainingHistoryStore, HISTORY_PATH, compare leaderboard
schemas.py                   # FeatureVectorChurn (extra=forbid), ErrorResponse, train/history models
predict_docs.py              # OpenAPI summary/description/examples for POST /predict (incl. 400/422/503)
model_docs.py                # OpenAPI text/examples for /model/train, /model/metrics, /model/compare
dataset.py                   # CSV → DataFrame, prepare, split, info
tests/test_dataset.py        # pytest (routes + train/save/load + predict errors + OpenAPI)
tests/test_history_and_metrics.py
tests/test_model_selection.py
tests/test_prepare_and_train.py  # unit: load/prepare/train/evaluate; integration: CSV → train → status → predict
tests/test_predict_clients.py
data/churn_dataset.csv
models/                      # joblib + .meta.json + training_history.json after POST /model/train
requirements.txt
```

## Data

CSV columns: `monthly_fee`, `usage_hours`, `support_requests`, `account_age_months`, `failed_payments`, `region`, `device_type`, `payment_method`, `autopay_enabled`, `churn`.

- **Features** (`FeatureVectorChurn`): all except `churn`
- **Target** `churn`: `int` 0/1 (training rows only)
- ~2000 rows. Column name is lowercase `churn`, not `Churn`.
- Split: `test_size=0.2`, `random_state=42`, `stratify=y` → 1600 train / 400 test.
- Cats in CSV: `region` africa/america/asia/europe; `device_type` desktop/mobile/tablet; `payment_method` card/crypto/paypal.

`ChurnDataset`: `df` (pandas), `records` (list of dicts), `rows` (Pydantic). Path: `dataset.py` next to `data/`. `is_ready()` is false if the CSV is missing or empty.

`NUM_COLS` / `CAT_COLS` live in `dataset.py`. `autopay_enabled` is treated as categorical.

## Model

- `Pipeline`: `ColumnTransformer` (num `StandardScaler`, cat `OneHotEncoder(handle_unknown="ignore")`) + estimator.
- Estimators: `logreg` → `LogisticRegression` (default `max_iter=1000`); `random_forest` → `RandomForestClassifier` (default `random_state=42`). Request `hyperparameters` override those defaults. Unknown `model_type` or a bad kwarg raises `ValueError` / `TypeError`.
- Fit on the **raw** training DataFrame; do not pass already-transformed `X_train_p` into `Pipeline.fit`.
- Predict: DataFrame with the same column names; `predict` + `predict_proba`. Cast numpy to `int`/`float` for JSON.
- `evaluate_churn_model` returns `accuracy`, `f1`, and `roc_auc` (null when the test split has one class).
- `MODEL_PATH` = `Path(__file__).parent / "models" / "churn_model.joblib"`.
- Sidecar `metadata_path` → `churn_model.meta.json` (`trained_at`, `metrics` including `training_config`). Do not dump metadata inside the joblib (keep `load_churn_model` returning a `Pipeline`).
- `save_churn_model(model, filepath, metadata=None)` / `load_churn_model` / `load_churn_metadata`.
- `try_load_churn_model` returns `None` if the file is missing (used at startup).
- Globals in `main.py`: `clf_fitted`, `model_trained_at`, `model_metrics`, `history_store`. Model globals are set on lifespan from disk and overwritten after successful `POST /model/train`. `history_store.load()` runs in the same lifespan.
- `HISTORY_PATH` = `models/training_history.json`. `TrainingHistoryStore.add_record` appends one run after a successful train. `GET /model/metrics` and `GET /model/compare` read that store.

Python 3.9: use `Union[...]` on FastAPI **route** annotations (`|` unions fail when FastAPI evaluates them). `from __future__ import annotations` is not enough for those.

## Public HTTP

| Method | Path | In | Out |
|--------|------|-----|-----|
| GET | `/` | — | `{"message": "ml churn service is running"}` |
| POST | `/predict` | one `FeatureVectorChurn` **or** a non-empty list | one `PredictionResponseChurn` or a list: `churn`, `probabilities` `{"0","1"}`. **503** if `clf_fitted` is `None` (`require_model`). **422** if validation fails. **400** `PREDICTION_FAILED` if preparation or `predict_churn` raises `ValueError` or `KeyError`. |
| GET | `/dataset/preview?top=5` | query `top` (default 5) | JSON array of `DatasetRowChurn` |
| GET | `/dataset/info` | — | `num_rows`, `num_columns`, `feature_names` (no `churn`), `churn_distribution` (class counts) |
| GET | `/dataset/split-info` | — | `train_size`, `test_size`, `churn_split` (counts + shares) |
| POST | `/model/train` | `TrainingConfigChurn`: `model_type`, `hyperparameters` | `accuracy`, `f1`, `roc_auc`, `training_config`. **400** `EMPTY_DATASET` if the CSV is missing or empty. **400** `INVALID_TRAINING_CONFIG` if `model_type` or hyperparameters are rejected (`details` is the request body). |
| GET | `/model/status` | — | always 200: `is_trained`, `trained_at`, `metrics` (nulls if unknown) |
| GET | `/model/schema` | — | JSON Schema of `FeatureVectorChurn` (`additionalProperties: false`) |
| GET | `/model/metrics` | `limit` (default 3, 1–100), optional `model_type` | `latest_metrics` + `history` (newest first) |
| GET | `/model/compare` | `metric` (`f1` default, also `roc_auc`, `accuracy`), optional `model_type`, `limit` (default 10) | `target_metric`, `total_runs`, `best_run`, `leaderboard` with `delta_from_best` |

JSON keys are snake_case. Do not return a pandas `DataFrame` from a route (not JSON). Use `list[DatasetRowChurn]` or `dict[str, Any]`, not `dict[str, str]` for mixed values.

Every error body is `ErrorResponse`: `code`, `message`, `details`. Handlers live in `exceptions.py` and are registered with `app.add_exception_handler` (`HTTPException`, `RequestValidationError`, `PredictionFailed`). Do not return FastAPI’s default `{"detail": ...}`.

`FeatureVectorChurn` sets `extra="forbid"`. `POST /predict` uses `Field(min_length=1)` on the list branch, so `[]` is a 422 before the pipeline.

OpenAPI copy for `/predict` lives in `predict_docs.py`. Train, metrics, and compare copy lives in `model_docs.py`. Example dicts stay on the models in `schemas.py`.

## Conventions

- Plan first. Do not add dependencies unless asked.
- Optional extras must not change existing public routes/defaults unless asked.
- After a code feature, add an offline pytest. Train/save tests should `monkeypatch` `main.MODEL_PATH` and `main.history_store` to `tmp_path` (see `isolated_storage` in `tests/test_history_and_metrics.py`).
- Do not commit `.venv/`, `__pycache__/`, `.env`, `.cursor/`.
- Do not import `tests/test_dataset.py` from other tests (debug-log side effect at import).

## Next likely steps

Day-10 error schema, train config, history, and compare are in place. Optional: OpenAPI error examples on dataset routes, or a demo script that prints example-client predictions without pytest `-s`.
