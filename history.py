from __future__ import annotations
import json
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4
from schemas import ModelComparisonResponse, RunComparisonItem, TrainingHistoryRecord

HISTORY_PATH = Path(__file__).resolve().parent / "models" / "training_history.json"

MetricName = Literal["accuracy", "f1", "roc_auc"]

class TrainingHistoryStore:
    def __init__(self, filepath: Path | str = HISTORY_PATH):
        self.filepath = Path(filepath)
        self.records: list[TrainingHistoryRecord] = []

    def load(self) -> list[TrainingHistoryRecord]:
        if not self.filepath.exists():
            self.records = []
            return self.records
        raw_data = json.loads(self.filepath.read_text(encoding="utf-8"))
        self.records = [TrainingHistoryRecord(**item) for item in raw_data]
        return self.records

    def save(self) -> None:
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        data = [record.model_dump() for record in self.records]
        self.filepath.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_record(
        self,
        trained_at: str,
        model_type: str,
        hyperparameters: dict,
        metrics: dict[str, float],
        dataset_rows: int | None = None,
    ) -> TrainingHistoryRecord:
        record = TrainingHistoryRecord(
            run_id=str(uuid4()),
            trained_at=trained_at,
            model_type=model_type,
            hyperparameters=hyperparameters,
            metrics=metrics,
            dataset_rows=dataset_rows,
        )
        self.records.append(record)
        self.save()
        return record

    def get_recent(
        self,
        limit: int = 3,
        model_type: Optional[str] = None,
    ) -> list[TrainingHistoryRecord]:
        items = self.records
        if model_type is not None:
            items = [r for r in items if r.model_type == model_type]
        # Returns last `limit` rows from the last one
        return list(reversed(items[-limit:]))
    
    def get_best_run(
        self,
        metric: MetricName = "f1",
        model_type: Optional[str] = None,
    ) -> Optional[TrainingHistoryRecord]:
        candidates = [
            r for r in self.records
            if r.metrics.get(metric) is not None
            and (model_type is None or r.model_type == model_type)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda r: r.metrics[metric] or 0.0)

    def compare(
        self,
        metric: MetricName = "f1",
        model_type: Optional[str] = None,
        limit: int = 10,
    ) -> ModelComparisonResponse:
        filtered = [
            r for r in self.records
            if r.metrics.get(metric) is not None
            and (model_type is None or r.model_type == model_type)
        ]

        sorted_runs = sorted(
            filtered,
            key=lambda r: r.metrics[metric] or 0.0,
            reverse=True,
        )

        best_run = sorted_runs[0] if sorted_runs else None
        best_score = best_run.metrics[metric] if best_run else None

        leaderboard = [
            RunComparisonItem(
                run_id=run.run_id,
                trained_at=run.trained_at,
                model_type=run.model_type,
                hyperparameters=run.hyperparameters,
                metrics=run.metrics,
                delta_from_best=(
                    round(run.metrics[metric] - best_score, 6)
                    if (run.metrics[metric] is not None and best_score is not None)
                    else None
                ),
            )
            for run in sorted_runs[:limit]
        ]

        return ModelComparisonResponse(
            target_metric=metric,
            total_runs=len(filtered),
            best_run=best_run,
            leaderboard=leaderboard,
        )