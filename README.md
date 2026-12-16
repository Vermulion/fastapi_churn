# fastapi_churn

## Aim

HTTP service for **customer churn**. It loads `data/churn_dataset.csv`, trains a scikit-learn pipeline, and predicts whether a customer leaves.

- `POST /model/train` fits the pipeline and saves it.
- `POST /predict` returns `churn` (`0` stayed, `1` left) and class probabilities.
- `GET /health` reports whether the model file is loaded and whether the CSV is ready.

Train once (or start with `models/churn_model.joblib` already on disk) before calling `/predict`.

## Setup

Python 3.9+. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use **`.venv`**, not Conda `(base)`. FastAPI is installed only in the venv.

## Run locally

```bash
source .venv/bin/activate
uvicorn main:app --reload
```

- API: <http://127.0.0.1:8000>
- Interactive docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>

On startup the app loads `models/churn_model.joblib`, `models/churn_model.meta.json`, and `models/training_history.json` if they exist. If the joblib file is missing, the service still starts. `/health` then returns `is_model_available: false` until `POST /model/train`.

## Run with Docker

From this folder (the file must be named `Dockerfile`):

```bash
docker build -t churn .
docker run --rm -p 8000:8000 churn
```

The image includes the Python packages and `data/churn_dataset.csv`. It does not include a fitted model, so the first start logs `no model loaded`. Open <http://127.0.0.1:8000/health>, then call the same `/model/train` and `/predict` requests as below. `docker logs` shows the service stderr. Stop the container with Ctrl+C.

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | `{"message": "ml churn service is running"}` |
| `GET` | `/health` | `is_model_available`, `dataset_is_loaded` |
| `POST` | `/predict` | One `FeatureVectorChurn` or a non-empty JSON array. Unknown fields are rejected. Returns `churn` + `probabilities`. **503** if not trained. **422** for a bad body. **400** if scoring fails. |
| `GET` | `/dataset/preview` | First `N` CSV rows as JSON. Query: `?top=5` |
| `GET` | `/dataset/info` | Row/column counts, feature names, `churn` class counts |
| `GET` | `/dataset/split-info` | Train/test sizes and churn class shares |
| `POST` | `/model/train` | Body: `model_type` (`logreg` or `random_forest`) and `hyperparameters`. Fits the pipeline, saves it + metadata, appends training history, returns test `accuracy`, `f1`, `roc_auc`, and `training_config`. |
| `GET` | `/model/status` | `is_trained`, `trained_at` (UTC ISO), test `metrics` |
| `GET` | `/model/schema` | JSON Schema for `FeatureVectorChurn` (`properties`, `required`, `examples`) |
| `GET` | `/model/metrics` | Latest model metrics + recent training history (`?limit=10&model_type=logreg`) |
| `GET` | `/model/compare` | Rank recorded runs by `f1`, `roc_auc`, or `accuracy` (`?metric=f1&model_type=random_forest&limit=10`) |

Example health check:

```bash
curl -s http://127.0.0.1:8000/health
```

### `POST /model/train`

```bash
curl -s -X POST http://127.0.0.1:8000/model/train \
  -H "Content-Type: application/json" \
  -d '{"model_type":"logreg","hyperparameters":{"C":1.0,"class_weight":"balanced"}}'
```

`model_type` is `logreg` or `random_forest`. `hyperparameters` overrides the estimator defaults (`max_iter` for logistic regression, `random_state` for the forest).

### `POST /predict`

One customer:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"monthly_fee":9.99,"usage_hours":27.92,"support_requests":1,"account_age_months":14,"failed_payments":1,"region":"america","device_type":"desktop","payment_method":"card","autopay_enabled":1}'
```

Example response:

```json
{"churn": 1, "probabilities": {"0": 0.31, "1": 0.69}}
```

(`churn` and probabilities depend on the fitted model; numbers above are illustrative.)

A JSON **array** of feature vectors returns a **list** of the same prediction objects.

## Error Handling

All API errors follow a unified JSON structure (`ErrorResponse`):

```json
{
  "code": "ERROR_CODE",
  "message": "Human-readable description",
  "details": null
}
```

### `POST /model/train` Errors

- **Dataset not loaded or empty (`400 Bad Request`):**

```json
{
  "code": "EMPTY_DATASET",
  "message": "Dataset is empty or not ready for training",
  "details": null
}
```

- **Unsupported `model_type` or invalid `hyperparameters` (`400 Bad Request`):**

```json
{
  "code": "INVALID_TRAINING_CONFIG",
  "message": "Unsupported model_type: xgboost",
  "details": {"model_type": "xgboost", "hyperparameters": {}}
}
```

A hyperparameter the estimator does not accept uses the same `code`. `details` is the request body.

### `POST /predict` Errors

- **Model not trained yet (`503 Service Unavailable`):**

```json
{
  "code": "MODEL_NOT_TRAINED",
  "message": "Model has not been trained yet. Call POST /model/train first.",
  "details": {
    "endpoint": "/model/train"
  }
}
```

- **Pipeline could not score the batch (`400 Bad Request`):** pandas/sklearn `ValueError` or `KeyError` inside preparation or `predict_churn`.

```json
{
  "code": "PREDICTION_FAILED",
  "message": "Feature columns do not match the trained pipeline",
  "details": null
}
```

- **Invalid value types, missing/extra features, or empty batch list `[]` (`422 Unprocessable Entity`):** `FeatureVectorChurn` uses `extra="forbid"`. An empty JSON array fails `min_length=1`.

```json
{
  "code": "VALIDATION_ERROR",
  "message": "Invalid input data",
  "details": [
    {
      "field": "monthly_fee",
      "issue": "Input should be a valid number, unable to parse string as a number",
      "type": "float_parsing"
    }
  ]
}
```

## Dataset

File: `data/churn_dataset.csv` (~2000 rows).

| Column | Role |
|--------|------|
| `monthly_fee`, `usage_hours` | float features |
| `support_requests`, `account_age_months`, `failed_payments` | int features |
| `autopay_enabled` | `0` or `1` in the file; the pipeline treats it as categorical |
| `region`, `device_type`, `payment_method` | string features |
| `churn` | label: `1` = left, `0` = stayed |

Categories in the CSV: `region` africa/america/asia/europe; `device_type` desktop/mobile/tablet; `payment_method` card/crypto/paypal.

Train/test split: 80/20, `random_state=42`, stratified on `churn` (1600 / 400 rows).

## Model

- sklearn `Pipeline`: `ColumnTransformer` (`StandardScaler` on numeric columns, `OneHotEncoder(handle_unknown="ignore")` on categoricals) + `LogisticRegression` or `RandomForestClassifier`.
- **Save / load:** `joblib` via `save_churn_model` / `load_churn_model` in `model.py`. Missing file: `try_load_churn_model` returns `None`.
- Path: `MODEL_PATH` → `models/churn_model.joblib`. Sidecar: `models/churn_model.meta.json` (`trained_at`, test `metrics` including `training_config`).
- After a successful `POST /model/train`, the pipeline and metadata are written to disk and kept in `clf_fitted` / `model_trained_at` / `model_metrics`.
- Each successful train also appends one record to `models/training_history.json` (`run_id`, `model_type`, `hyperparameters`, metrics, `dataset_rows`). `GET /model/metrics` reads that file. `GET /model/compare` ranks runs by `f1`, `roc_auc`, or `accuracy`.

## Tests

```bash
pytest
```

Uses FastAPI `TestClient` (needs `httpx`). Train-endpoint tests patch `main.MODEL_PATH` to a pytest `tmp_path` so they do not write the real `models/` file.

`tests/test_prepare_and_train.py` calls `load_dataframe`, `prepare_data`, `train`, `predict_churn`, and `evaluate_churn_model` with no HTTP. Its last test is the full route flow: read `churn_dataset.csv`, `POST /model/train`, `GET /model/status`, `POST /predict`.

Example customers: `tests/test_predict_clients.py`. To **print** predictions in the terminal:

```bash
pytest tests/test_predict_clients.py -s -v
```

## Project layout

```
Dockerfile                     image: install requirements, copy the app and CSV, run Uvicorn
main.py                         FastAPI routes, lifespan, clf_fitted, history_store
exceptions.py                   ErrorResponse handlers (HTTP, validation, prediction)
model.py                        Pipeline, train, evaluate, joblib save/load
history.py                      TrainingHistoryStore (metrics + compare)
schemas.py                      Pydantic models, including ErrorResponse
predict_docs.py                 OpenAPI text/examples for POST /predict
model_docs.py                   OpenAPI text/examples for train, metrics, compare
dataset.py                      CSV load, prepare, split, info
tests/test_dataset.py           routes, train/save/load, predict errors, OpenAPI
tests/test_health.py            GET /health with and without a fitted model
tests/test_logging.py           dataset, train, predict, and error log lines
tests/test_history_and_metrics.py   history store, metrics, compare, train errors
tests/test_model_selection.py   logreg / random forest hyperparameters
tests/test_prepare_and_train.py CSV load, prepare, train, evaluate, and the train → status → predict flow
tests/test_predict_clients.py   example customers on /predict
data/                           churn_dataset.csv
models/                         joblib, .meta.json, training_history.json after train
```

- **`FeatureVectorChurn`**: inputs for prediction (no label). Extra fields are forbidden.
- **`DatasetRowChurn`**: one training row (features + `churn`).
- **`PredictionResponseChurn`**: `churn` + `probabilities`.
- **`TrainingConfigChurn`**: `model_type` + `hyperparameters` for `POST /model/train`.
- **`ModelStatus`**: `is_trained`, `trained_at`, `metrics`.
- **`ErrorResponse`**: `code`, `message`, `details` for every error body.

## Libraries

- **FastAPI** — HTTP API, validation, OpenAPI `/docs`.
- **Uvicorn** — server that runs the FastAPI app.
- **pandas** — read the CSV and build a DataFrame for `Pipeline.predict`.
- **scikit-learn** — split, preprocess, LogisticRegression, metrics.
- **joblib** — persist the fitted pipeline (comes with scikit-learn).
- **pytest** / **httpx** — offline tests of routes and save/load.

## Git

`.venv/` and `.cursor/` are gitignored. Do not commit the virtualenv.
