from __future__ import annotations

from pathlib import Path


class ArtifactStore:
    def __init__(self, experiments_dir: Path) -> None:
        self.experiments_dir = experiments_dir

    def ensure_layout(self) -> None:
        for relative in ("tasks", "reports", "artifacts"):
            (self.experiments_dir / relative).mkdir(parents=True, exist_ok=True)

    def task_dir(self, run_id: str, task_type: str) -> Path:
        path = self.experiments_dir / "tasks" / run_id / task_type
        path.mkdir(parents=True, exist_ok=True)
        return path

    def report_dir(self, run_id: str) -> Path:
        path = self.experiments_dir / "reports" / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def artifacts_dir(self, run_id: str) -> Path:
        path = self.experiments_dir / "artifacts" / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run_dir(self, run_id: str) -> Path:
        path = self.experiments_dir / "artifacts" / "_runs" / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def manifest_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "manifest.json"
