from __future__ import annotations

import shutil
import unittest
from pathlib import Path

from app.artifact_store import ArtifactStore
from app.contracts import TaskResult
from app.run_manifest import RunManifestStore


class RunManifestStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base_dir = Path("tests/.tmp_manifest")
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_store = ArtifactStore(self.base_dir)
        self.artifact_store.ensure_layout()
        self.store = RunManifestStore(self.artifact_store)

    def tearDown(self) -> None:
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)

    def test_record_and_find_task_by_inputs(self) -> None:
        artifact_path = self.artifact_store.task_dir("run_1", "build_report") / "report.json"
        artifact_path.write_text("{}", encoding="utf-8")
        result = TaskResult(
            task_type="build_report",
            run_id="run_1",
            status="completed",
            summary="built report",
            artifact_paths=[str(artifact_path)],
            payload={"strategy_cagr": 0.1},
        )

        self.store.record("run_1", result, command="build-report", inputs={"dataset_id": "sample"})
        cached = self.store.find_task("run_1", "build_report", {"dataset_id": "sample"})

        self.assertIsNotNone(cached)
        assert cached is not None
        self.assertEqual(cached.run_id, "run_1")
        self.assertEqual(cached.summary, "built report")
        self.assertEqual(cached.payload["strategy_cagr"], 0.1)


if __name__ == "__main__":
    unittest.main()
