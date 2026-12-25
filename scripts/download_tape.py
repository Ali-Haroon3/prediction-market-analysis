"""Download a range of days of Kalshi's public tape.

Usage:
    uv run scripts/download_tape.py --start 2026-09-01 --end 2026-11-14
    uv run scripts/download_tape.py                 # new days since the last download, or the last 30 days
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.indexers.kalshi.public_tape import KalshiPublicTapeIndexer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Kalshi's public daily files to data/kalshi/public_tape")
    parser.add_argument("--start", type=date.fromisoformat, help="first Eastern trading day (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, help="last Eastern trading day (YYYY-MM-DD)")
    parser.add_argument("--kinds", nargs="+", choices=["trades", "markets"], default=["trades", "markets"])
    parser.add_argument("--include-parlays", action="store_true", help="keep multi-leg KXMVE markets")
    args = parser.parse_args()
    KalshiPublicTapeIndexer(args.start, args.end, tuple(args.kinds), args.include_parlays).run()


if __name__ == "__main__":
    main()
