from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    workspace_dir: Path
    data_dir: Path
    experiments_dir: Path
    models_dir: Path
    logs_dir: Path
    qlib_provider_uri: str
    mlflow_tracking_uri: str
    llm_provider: str
    llm_model: str
    llm_api_key: str

    @classmethod
    def from_env(cls) -> "Settings":
        default_workspace = Path(__file__).resolve().parents[2]
        _load_dotenv_file(default_workspace / ".env")
        workspace_dir = Path(os.getenv("QUANTLAB_WORKSPACE_DIR", str(default_workspace)))
        return cls(
            workspace_dir=workspace_dir,
            data_dir=Path(os.getenv("QUANTLAB_DATA_DIR", workspace_dir / "data")),
            experiments_dir=Path(
                os.getenv("QUANTLAB_EXPERIMENTS_DIR", workspace_dir / "experiments")
            ),
            models_dir=Path(os.getenv("QUANTLAB_MODELS_DIR", workspace_dir / "models")),
            logs_dir=Path(os.getenv("QUANTLAB_LOGS_DIR", workspace_dir / "logs")),
            qlib_provider_uri=os.getenv("QLIB_PROVIDER_URI", str(workspace_dir / "data" / "qlib")),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
            llm_provider=os.getenv("LLM_PROVIDER", "unset"),
            llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
        )

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.experiments_dir, self.models_dir, self.logs_dir):
            path.mkdir(parents=True, exist_ok=True)

        for relative in ("tasks", "reports", "artifacts", "mlruns"):
            (self.experiments_dir / relative).mkdir(parents=True, exist_ok=True)

        for relative in ("runtime", "agents", "backtests", "validators"):
            (self.logs_dir / relative).mkdir(parents=True, exist_ok=True)


def _load_dotenv_file(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)
