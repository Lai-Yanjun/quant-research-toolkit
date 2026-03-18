from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    _maybe_reexec_with_qlib_runtime(project_root)
    runtime_dir = project_root / "runtime"
    sys.path.insert(0, str(runtime_dir))

    from app.cli import main as cli_main

    cli_main()


def _maybe_reexec_with_qlib_runtime(project_root: Path) -> None:
    if os.environ.get("QUANTLAB_RUNTIME_BOOTSTRAPPED") == "1":
        return

    compatible_runtime = project_root / ".conda-qlib" / "python.exe"
    if not compatible_runtime.exists():
        return

    current = Path(sys.executable).resolve()
    if current == compatible_runtime.resolve():
        return

    if sys.version_info < (3, 12):
        return

    env = os.environ.copy()
    env["QUANTLAB_RUNTIME_BOOTSTRAPPED"] = "1"
    raise SystemExit(subprocess.call([str(compatible_runtime), str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


if __name__ == "__main__":
    main()
