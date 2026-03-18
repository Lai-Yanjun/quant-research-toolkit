from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path


def _patch_qlib_mlflow_tmpdir() -> None:
    if os.environ.get("QUANTLAB_QLIB_SAFE_TMP") != "1":
        return

    tmp_root = os.environ.get("QUANTLAB_QLIB_SAFE_TMP_ROOT")
    if not tmp_root:
        return

    try:
        from qlib.utils.serial import Serializable
        from qlib.workflow.recorder import MLflowRecorder
    except Exception:
        return

    if getattr(MLflowRecorder.save_objects, "__name__", "") == "_quantlab_save_objects":
        return

    def _quantlab_save_objects(self, local_path=None, artifact_path=None, **kwargs):
        assert self.uri is not None, "Please start the experiment and recorder first before using recorder directly."
        if local_path is not None:
            path = Path(local_path)
            if path.is_dir():
                self.client.log_artifacts(self.id, local_path, artifact_path)
            else:
                self.client.log_artifact(self.id, local_path, artifact_path)
            return

        safe_root = Path(tmp_root).resolve()
        safe_root.mkdir(parents=True, exist_ok=True)
        temp_dir = safe_root / f"qlib_artifact_{uuid.uuid4().hex}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            for name, data in kwargs.items():
                path = temp_dir / name
                Serializable.general_dump(data, path)
                self.client.log_artifact(self.id, path, artifact_path)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    MLflowRecorder.save_objects = _quantlab_save_objects


_patch_qlib_mlflow_tmpdir()
