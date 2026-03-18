from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.artifact_store import ArtifactStore
from app.contracts import TaskResult, TaskType


class ManifestTaskRecord(BaseModel):
    entry_id: str
    task_type: TaskType
    command: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    status: str
    summary: str
    artifact_paths: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    updated_at: str


class RunManifest(BaseModel):
    run_id: str
    task_records: list[ManifestTaskRecord] = Field(default_factory=list)


class RunManifestStore:
    def __init__(self, artifact_store: ArtifactStore) -> None:
        self.artifact_store = artifact_store

    def load(self, run_id: str) -> RunManifest:
        path = self.artifact_store.manifest_path(run_id)
        if not path.exists():
            return RunManifest(run_id=run_id)
        return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, manifest: RunManifest) -> None:
        path = self.artifact_store.manifest_path(manifest.run_id)
        path.write_text(
            json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def record(
        self,
        run_id: str,
        task_result: TaskResult,
        command: str,
        inputs: dict[str, Any] | None = None,
    ) -> TaskResult:
        payload = inputs or {}
        entry_id = self._entry_id(task_result.task_type, payload)
        record = ManifestTaskRecord(
            entry_id=entry_id,
            task_type=task_result.task_type,
            command=command,
            inputs=payload,
            status=task_result.status,
            summary=task_result.summary,
            artifact_paths=task_result.artifact_paths,
            payload=task_result.payload,
            updated_at=datetime.now(UTC).isoformat(),
        )
        manifest = self.load(run_id)
        manifest.task_records = [item for item in manifest.task_records if item.entry_id != entry_id]
        manifest.task_records.append(record)
        self.save(manifest)
        return task_result

    def find_task(
        self,
        run_id: str,
        task_type: TaskType,
        inputs: dict[str, Any] | None = None,
    ) -> TaskResult | None:
        manifest = self.load(run_id)
        if inputs is not None:
            target_id = self._entry_id(task_type, inputs)
            for record in manifest.task_records:
                if record.entry_id == target_id and self._artifacts_exist(record.artifact_paths):
                    return self._to_task_result(run_id, record)
            return None

        for record in reversed(manifest.task_records):
            if record.task_type == task_type and self._artifacts_exist(record.artifact_paths):
                return self._to_task_result(run_id, record)
        return None

    def find_record(
        self,
        run_id: str,
        task_type: TaskType,
        inputs: dict[str, Any] | None = None,
    ) -> ManifestTaskRecord | None:
        manifest = self.load(run_id)
        if inputs is not None:
            target_id = self._entry_id(task_type, inputs)
            for record in manifest.task_records:
                if record.entry_id == target_id and self._artifacts_exist(record.artifact_paths):
                    return record
            return None

        for record in reversed(manifest.task_records):
            if record.task_type == task_type and self._artifacts_exist(record.artifact_paths):
                return record
        return None

    def _to_task_result(self, run_id: str, record: ManifestTaskRecord) -> TaskResult:
        return TaskResult(
            task_type=record.task_type,
            run_id=run_id,
            status=record.status,  # overwritten by caller when needed
            summary=record.summary,
            artifact_paths=record.artifact_paths,
            payload=record.payload,
        )

    def _entry_id(self, task_type: TaskType, inputs: dict[str, Any]) -> str:
        raw = json.dumps(inputs, ensure_ascii=False, sort_keys=True, default=str)
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
        return f"{task_type}:{digest}"

    def _artifacts_exist(self, artifact_paths: list[str]) -> bool:
        return all(Path(path).exists() for path in artifact_paths)
