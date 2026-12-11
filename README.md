# fastapi_churn

Training **HTTP service** (Python + FastAPI) for **customer churn**: train a sklearn pipeline and predict whether a customer leaves from usage and account fields.

This is homework. `POST /predict` returns predicted `churn` (0/1) and class probabilities. Train first (or have a saved model on disk).

## Setup

Python 3.9+. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use **`.venv`**, not Conda `(base)`. FastAPI is installed only in the venv.

## Run

```bash
source .venv/bin/activate
uvicorn main:app --reload
```

- API: <http://127.0.0.1:8000>
- Interactive docs: <http://127.0.0.1:8000/docs> (`POST /predict` has request/response examples)

On startup the app loads `models/churn_model.joblib` and `models/churn_model.meta.json` if they exist. If the joblib file is missing, the service still starts (`clf_fitted` is `None` until `POST /model/train`).

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Health check |
| `POST` | `/predict` | One `FeatureVectorChurn` or a non-empty JSON array. Returns `churn` + `probabilities`. **503** if not trained. |
| `GET` | `/dataset/preview` | First `N` CSV rows as JSON. Query: `?top=5` |
| `GET` | `/dataset/info` | Row/column counts, feature names, `churn` class counts |
| `GET` | `/dataset/split-info` | Train/test sizes and churn class shares |
| `POST` | `/model/train` | Fit the pipeline, save it + metadata, return test `accuracy`, `f1`, and `training_config` |
| `GET` | `/model/status` | `is_trained`, `trained_at` (UTC ISO), test `metrics` |
| `GET` | `/model/schema` | JSON Schema for `FeatureVectorChurn` (`properties`, `required`, `examples`) |
| `GET` | `/model/metrics` | Latest model metrics + recent training history (`?limit=10&model_type=logreg`) |
| `GET` | `/model/compare` | Rank recorded runs by `f1`, `roc_auc`, or `accuracy` (`?metric=f1&model_type=random_forest&limit=10`) |

Example health check:

```bash
curl -s http://127.0.0.1:8000/
```

Example train (after Uvicorn is up):

```bash
curl -s -X POST http://127.0.0.1:8000/model/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "logreg", "hyperparameters": {"C": 1.0}}'
```

Example predict (one customer):

```bash
curl -s http://127.0.0.1:8000/predict \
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
  "details": null
}
```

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

- **Invalid value types, missing/extra features, or empty batch list `[]` (`422 Unprocessable Entity`):**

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
| `support_requests`, `account_age_months`, `failed_payments`, `autopay_enabled` | int features |
| `region`, `device_type`, `payment_method` | string features |
| `churn` | label: `1` = left, `0` = stayed |

Categories in the CSV: `region` africa/america/asia/europe; `device_type` desktop/mobile/tablet; `payment_method` card/crypto/paypal.

Train/test split: 80/20, `random_state=42`, stratified on `churn` (1600 / 400 rows).

## Model

- sklearn `Pipeline`: `ColumnTransformer` (`StandardScaler` on numeric columns, `OneHotEncoder(handle_unknown="ignore")` on categoricals) + `LogisticRegression` or `RandomForestClassifier`.
- **Save / load:** `joblib` via `save_churn_model` / `load_churn_model` in `model.py`. Missing file: `try_load_churn_model` returns `None`.
- Path: `MODEL_PATH` → `models/churn_model.joblib`. Sidecar: `models/churn_model.meta.json` (`trained_at`, test `metrics` including `training_config`).
- After a successful `POST /model/train`, the pipeline and metadata are written to disk and kept in `clf_fitted` / `model_trained_at` / `model_metrics`.

## Tests

```bash
pytest
```

Uses FastAPI `TestClient` (needs `httpx`). Train-endpoint tests patch `main.MODEL_PATH` to a pytest `tmp_path` so they do not write the real `models/` file.

Example customers: `tests/test_predict_clients.py`. To **print** predictions in the terminal:

```bash
pytest tests/test_predict_clients.py -s -v
```

## Project layout

```
main.py                    FastAPI routes, lifespan, clf_fitted
model.py                   Pipeline, train, joblib save/load, metadata sidecar
schemas.py                 Pydantic models
predict_docs.py            OpenAPI text/examples for POST /predict
dataset.py                 CSV load, prepare, split, info
tests/test_dataset.py      pytest (routes, train, save/load, OpenAPI)
tests/test_predict_clients.py   example customers on /predict
data/                      churn_dataset.csv
models/                    fitted pipeline + .meta.json after train
```

- **`FeatureVectorChurn`**: inputs for prediction (no label).
- **`DatasetRowChurn`**: one training row (features + `churn`).
- **`PredictionResponseChurn`**: `churn` + `probabilities`.
- **`ModelStatus`**: `is_trained`, `trained_at`, `metrics`.

## Libraries

- **FastAPI** — HTTP API, validation, OpenAPI `/docs`.
- **Uvicorn** — server that runs the FastAPI app.
- **pandas** — read the CSV and build a DataFrame for `Pipeline.predict`.
- **scikit-learn** — split, preprocess, LogisticRegression, metrics.
- **joblib** — persist the fitted pipeline (comes with scikit-learn).
- **pytest** / **httpx** — offline tests of routes and save/load.

## Git

`.venv/` and `.cursor/` are gitignored. Do not commit the virtualenv.
