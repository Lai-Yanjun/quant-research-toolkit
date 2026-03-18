from __future__ import annotations

import argparse
from pathlib import Path

from qlib.tests.data import GetData


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Qlib sample provider data into the project workspace.")
    parser.add_argument("--target-dir", default="data/qlib")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--region", default="cn")
    parser.add_argument("--name", default="qlib_data")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    target_dir = Path(args.target_dir).resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    GetData().qlib_data(
        name=args.name,
        target_dir=str(target_dir),
        interval=args.interval,
        region=args.region,
        exists_skip=not args.force,
        delete_old=args.force,
    )
    print(target_dir)


if __name__ == "__main__":
    main()
