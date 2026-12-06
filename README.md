# fastapi_churn

Training **HTTP service** (Python + FastAPI) for **customer churn**: train a sklearn pipeline and later predict whether a customer leaves from usage and account fields.

This is homework. `POST /predict` still **echoes** the request body. Training, split info, and saving/loading the pipeline are in place.

## Setup

Python 3.9+. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
uvicorn main:app --reload
```

- API: <http://127.0.0.1:8000>
- Interactive docs: <http://127.0.0.1:8000/docs>

On startup the app tries to load a fitted pipeline from disk into `clf_fitted`. If the file is missing, the service still starts (`clf_fitted` is `None` until `POST /model/train`).

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Health check |
| `POST` | `/predict` | Body: feature vector (no `churn`). Echoes the same JSON. |
| `GET` | `/dataset/preview` | First `N` CSV rows as JSON. Query: `?top=5` |
| `GET` | `/dataset/info` | Row/column counts, feature names, `churn` class counts |
| `GET` | `/dataset/split-info` | Train/test sizes and churn class shares |
| `POST` | `/model/train` | Fit the pipeline, save it, return test `accuracy` and `f1` |

Example health check:

```bash
curl -s http://127.0.0.1:8000/
```

Example train (after Uvicorn is up):

```bash
curl -s -X POST http://127.0.0.1:8000/model/train
```

Example predict:

```bash
curl -s http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"monthly_fee":9.99,"usage_hours":27.92,"support_requests":1,"account_age_months":14,"failed_payments":1,"region":"america","device_type":"desktop","payment_method":"card","autopay_enabled":1}'
```

## Dataset

File: `data/churn_dataset.csv` (~2000 rows).

| Column | Role |
|--------|------|
| `monthly_fee`, `usage_hours` | float features |
| `support_requests`, `account_age_months`, `failed_payments`, `autopay_enabled` | int features |
| `region`, `device_type`, `payment_method` | string features |
| `churn` | label: `1` = left, `0` = stayed |

Train/test split: 80/20, `random_state=42`, stratified on `churn` (1600 / 400 rows).

## Model

- sklearn `Pipeline`: `ColumnTransformer` (`StandardScaler` on numeric columns, `OneHotEncoder(handle_unknown="ignore")` on categoricals) + `LogisticRegression`.
- **Save / load:** `joblib` via `save_churn_model` / `load_churn_model` in `model.py`. Missing file: `try_load_churn_model` returns `None` (startup does not crash).
- Path: `MODEL_PATH` in `model.py` → `models/churn_model.joblib`.
- After a successful `POST /model/train`, the fitted pipeline is written to that path and also kept in `clf_fitted`.

## Tests

```bash
pytest
```

Uses FastAPI `TestClient` (needs `httpx`). Train-endpoint tests patch `main.MODEL_PATH` to a pytest `tmp_path` so they do not write the real `models/` file.

## Project layout

```
main.py              FastAPI routes, lifespan, clf_fitted
model.py             Pipeline, train, joblib save/load
schemas.py           Pydantic models
dataset.py           CSV load, prepare, split, info
tests/               pytest
data/                churn_dataset.csv
models/              fitted pipeline (created after train)
```

- **`FeatureVectorChurn`**: inputs for prediction (no label).
- **`DatasetRowChurn`**: one training row (features + `churn`).

## Libraries

- **FastAPI** — HTTP API, validation, OpenAPI `/docs`.
- **Uvicorn** — server that runs the FastAPI app.
- **pandas** — read the CSV and compute dataset info.
- **scikit-learn** — split, preprocess, LogisticRegression, metrics.
- **joblib** — persist the fitted pipeline (comes with scikit-learn).
- **pytest** / **httpx** — offline tests of routes and save/load.

## Git

`.venv/` and `.cursor/` are gitignored. Do not commit the virtualenv.
