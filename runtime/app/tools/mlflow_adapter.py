from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.artifact_store import ArtifactStore
from app.contracts import TaskResult

try:
    import mlflow
except Exception:  # pragma: no cover
    mlflow = None


class MLflowAdapter:
    def __init__(self, artifact_store: ArtifactStore, tracking_uri: str) -> None:
        self.artifact_store = artifact_store
        self.tracking_uri = tracking_uri
        if mlflow is not None:
            mlflow.set_tracking_uri(tracking_uri)

    def record_task(self, run_id: str, task_result: TaskResult) -> TaskResult:
        task_dir = self.artifact_store.task_dir(run_id, "record_task")
        output_path = task_dir / f"{task_result.task_type}.json"
        output_path.write_text(json.dumps(task_result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

        if mlflow is not None:
            mlflow.set_experiment("quant_toolkit")
            with mlflow.start_run(run_name=f"{run_id}:{task_result.task_type}"):
                mlflow.log_params({"task_type": task_result.task_type, "status": task_result.status})
                for key, value in task_result.payload.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(key, value)
                for artifact_path in task_result.artifact_paths:
                    artifact = Path(artifact_path)
                    if artifact.exists():
                        mlflow.log_artifact(str(artifact))

        return TaskResult(
            task_type="build_report" if task_result.task_type == "build_report" else task_result.task_type,
            run_id=run_id,
            status="completed",
            summary=f"已记录任务 `{task_result.task_type}`",
            artifact_paths=[str(output_path)],
            payload={"tracking_uri": self.tracking_uri, "recorded_task": task_result.task_type},
        )
