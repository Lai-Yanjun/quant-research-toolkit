from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download historical candles from OKX and save canonical CSV data.")
    parser.add_argument("--inst-id", default="BTC-USDT-SWAP")
    parser.add_argument("--bar", default="1H")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--skip-funding", action="store_true")
    parser.add_argument("--taker-fee-rate", type=float, default=0.0005)
    parser.add_argument("--maker-fee-rate", type=float, default=0.0002)
    parser.add_argument("--slippage-bps", type=float, default=1.0)
    parser.add_argument("--output", default="data/okx_btc_usdt_swap_1h.csv")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "runtime"))

    from app.okx_downloader import OKXDownloader

    result = OKXDownloader().download_candles(
        output_path=project_root / args.output,
        inst_id=args.inst_id,
        bar=args.bar,
        start=args.start,
        end=args.end,
        limit=args.limit,
        include_funding=not args.skip_funding,
        taker_fee_rate=args.taker_fee_rate,
        maker_fee_rate=args.maker_fee_rate,
        slippage_bps=args.slippage_bps,
    )
    print(f"output={result.output_path}")
    print(f"rows={result.row_count}")
    print(f"start_time={result.start_time}")
    print(f"end_time={result.end_time}")


if __name__ == "__main__":
    main()
