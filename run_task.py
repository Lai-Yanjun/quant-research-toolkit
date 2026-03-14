from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    runtime_dir = project_root / "runtime"
    sys.path.insert(0, str(runtime_dir))

    from app.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
