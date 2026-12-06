# AGENTS.md

Short context for coding agents. Do not duplicate `.cursor/rules/student-workflow.mdc`.

## What this is

Python **FastAPI** service for **customer churn** (homework). Dataset: `data/churn_dataset.csv`. GitHub repo name: `fastapi_churn`.

## Stack

- Python 3.9 (venv `.venv/`)
- FastAPI 0.128.x, Uvicorn 0.39.x, pandas 2.3.x, scikit-learn 1.6.x, Pydantic v2 (via FastAPI)
- pytest 8.x, httpx 0.28.x (in `requirements.txt`)
- joblib (via scikit-learn; persist fitted `Pipeline`)
- Run: `uvicorn main:app --reload` → `http://127.0.0.1:8000` (`/docs`)
- Tests: `pytest`

## Layout

```
main.py                 # FastAPI app; ChurnDataset at import; clf_fitted via lifespan
model.py                # Pipeline, train, MODEL_PATH, save/load/try_load
schemas.py              # FeatureVectorChurn, DatasetRowChurn
dataset.py              # CSV → DataFrame, prepare, split, info
tests/test_dataset.py   # pytest (routes + train/save/load)
data/churn_dataset.csv
models/                 # joblib file after POST /model/train
requirements.txt
```

## Data

CSV columns: `monthly_fee`, `usage_hours`, `support_requests`, `account_age_months`, `failed_payments`, `region`, `device_type`, `payment_method`, `autopay_enabled`, `churn`.

- **Features** (`FeatureVectorChurn`): all except `churn`
- **Target** `churn`: `int` 0/1 (training rows only)
- ~2000 rows. Column name is lowercase `churn`, not `Churn`.
- Split: `test_size=0.2`, `random_state=42`, `stratify=y` → 1600 train / 400 test.

`ChurnDataset`: `df` (pandas), `records` (list of dicts), `rows` (Pydantic). Path: `dataset.py` next to `data/`. `is_ready()` is false if the CSV is missing or empty.

`NUM_COLS` / `CAT_COLS` live in `dataset.py`. `autopay_enabled` is treated as categorical.

## Model

- `Pipeline`: `ColumnTransformer` (num `StandardScaler`, cat `OneHotEncoder(handle_unknown="ignore")`) + `LogisticRegression(max_iter=1000)`.
- Fit on the **raw** training DataFrame; do not pass already-transformed `X_train_p` into `Pipeline.fit`.
- `MODEL_PATH` = `Path(__file__).parent / "models" / "churn_model.joblib"`.
- `save_churn_model` / `load_churn_model` (joblib). `load_churn_model` raises `FileNotFoundError` if missing.
- `try_load_churn_model` returns `None` if the file is missing (used at startup).
- Global `clf_fitted` in `main.py`: set on lifespan from disk; overwritten after successful `POST /model/train` (then saved to `MODEL_PATH`).

## Public HTTP

| Method | Path | In | Out |
|--------|------|-----|-----|
| GET | `/` | — | `{"message": "ml churn service is running"}` |
| POST | `/predict` | JSON `FeatureVectorChurn` (no `churn`) | **Temporary echo** of the same fields (`-> FeatureVectorChurn`) |
| GET | `/dataset/preview?top=5` | query `top` (default 5) | JSON array of `DatasetRowChurn` |
| GET | `/dataset/info` | — | `num_rows`, `num_columns`, `feature_names` (no `churn`), `churn_distribution` (class counts) |
| GET | `/dataset/split-info` | — | `train_size`, `test_size`, `churn_split` (counts + shares) |
| POST | `/model/train` | — | `accuracy`, `f1` on the test split; 400 if dataset not ready |

JSON keys are snake_case. Do not return a pandas `DataFrame` from a route (not JSON). Use `list[DatasetRowChurn]` or `dict[str, Any]`, not `dict[str, str]` for mixed values.

Do not change `/predict` from echo unless asked.

## Conventions

- Plan first. Do not add dependencies unless asked.
- Optional extras must not change existing public routes/defaults unless asked.
- After a code feature, add an offline pytest. Train/save tests should `monkeypatch` `main.MODEL_PATH` to `tmp_path`.
- Do not commit `.venv/`, `__pycache__/`, `.env`, `.cursor/`.

## Next likely steps

Wire `POST /predict` to `clf_fitted` (return predicted `churn`, not an echo). 400/503 if no model is loaded.
