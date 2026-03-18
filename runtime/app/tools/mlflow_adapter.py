from __future__ import annotations

import json
from pathlib import Path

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
        self.local_tracking_uri = (artifact_store.experiments_dir / "mlruns").resolve().as_uri()

    def record_task(self, run_id: str, task_result: TaskResult) -> TaskResult:
        task_dir = self.artifact_store.task_dir(run_id, "record_task")
        output_path = task_dir / f"{task_result.task_type}.json"
        output_path.write_text(json.dumps(task_result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

        mlflow_status = "dependency_unavailable"
        resolved_tracking_uri = None
        provider_message = None
        summary = f"Stored task `{task_result.task_type}` metadata locally; MLflow dependency unavailable."

        if mlflow is not None:
            try:
                self._log_to_mlflow(run_id, task_result, self.tracking_uri)
                mlflow_status = "recorded"
                resolved_tracking_uri = self.tracking_uri
                summary = f"Recorded task `{task_result.task_type}` to MLflow metadata."
            except Exception as exc:
                provider_message = str(exc)
                if self.tracking_uri != self.local_tracking_uri:
                    try:
                        self._log_to_mlflow(run_id, task_result, self.local_tracking_uri)
                        mlflow_status = "local_fallback"
                        resolved_tracking_uri = self.local_tracking_uri
                        summary = (
                            f"Recorded task `{task_result.task_type}` to MLflow metadata via local fallback."
                        )
                    except Exception as fallback_exc:
                        mlflow_status = "local_metadata_only"
                        provider_message = f"{provider_message} | local fallback: {fallback_exc}"
                        summary = (
                            f"Stored task `{task_result.task_type}` metadata locally; MLflow recording failed."
                        )
                else:
                    mlflow_status = "local_metadata_only"
                    summary = f"Stored task `{task_result.task_type}` metadata locally; MLflow recording failed."

        return TaskResult(
            task_type="record_task",
            run_id=run_id,
            status="completed",
            summary=summary,
            artifact_paths=[str(output_path)],
            payload={
                "tracking_uri": self.tracking_uri,
                "resolved_tracking_uri": resolved_tracking_uri,
                "recorded_task": task_result.task_type,
                "mlflow_available": mlflow is not None,
                "mlflow_status": mlflow_status,
                "provider_message": provider_message,
                "metadata_path": str(output_path),
            },
        )

    def _log_to_mlflow(self, run_id: str, task_result: TaskResult, tracking_uri: str) -> None:
        if mlflow is None:  # pragma: no cover
            return
        mlflow.set_tracking_uri(tracking_uri)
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
