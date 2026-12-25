"""Indexer for Kalshi's public daily tape.

Kalshi publishes every trade and a daily summary of every market as one file per US/Eastern trading day in a public
S3 bucket. No API key and no rate limits, and the full history since 2021-06-28 is there. A new day usually appears
between 07:00 and 10:00 UTC.

Output, one file per trading day, sorted by ticker and time:
    data/kalshi/public_tape/trades/YYYY-MM-DD.parquet    ticker, series, created_time (UTC), yes_price ($), contracts
    data/kalshi/public_tape/markets/YYYY-MM-DD.parquet   ticker, series, status, open_interest, volume, block_volume,
                                                         high, low (cents)

What to know before using it:
    - There is no trade id, no taker side and no quote. Use the API indexer when you need the taker side.
    - YES prices were floored to whole cents until 2026-09-02. Sub-cent prices are exact from 2026-09-03.
    - Timestamps were truncated to whole seconds until early December 2026.
    - On the nights the clocks go back, the repeated hour is stamped one hour late in the source.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import httpx
from tqdm import tqdm

from src.common.client import retry_request
from src.common.indexer import Indexer

PUBLIC_BUCKET = "https://kalshi-public-docs.s3.amazonaws.com"
TAPE_DIR = Path("data/kalshi/public_tape")
DEFAULT_DAYS = 30

# Source file name prefix and the query that turns one source file into our schema.
_KINDS = {
    "trades": (
        "trade_data",
        """
        SELECT ticker_name AS ticker, report_ticker AS series, create_ts AS created_time,
               price AS yes_price, contracts_traded AS contracts
        FROM read_json(?, format = 'array', columns = {
            ticker_name: 'VARCHAR', report_ticker: 'VARCHAR', create_ts: 'TIMESTAMPTZ',
            price: 'DECIMAL(6,4)', contracts_traded: 'DECIMAL(18,2)'})
        WHERE CAST(create_ts AT TIME ZONE 'America/New_York' AS DATE) = CAST(? AS DATE) AND {parlays}
        ORDER BY ticker, created_time
        """,
    ),
    "markets": (
        "market_data",
        """
        SELECT ticker_name AS ticker, report_ticker AS series, status, open_interest,
               daily_volume AS volume, block_volume, high, low
        FROM read_json(?, format = 'array', columns = {
            ticker_name: 'VARCHAR', report_ticker: 'VARCHAR', status: 'VARCHAR', open_interest: 'DECIMAL(18,2)',
            daily_volume: 'DECIMAL(18,2)', block_volume: 'DECIMAL(18,2)', high: 'DOUBLE', low: 'DOUBLE'})
        WHERE (open_interest > 0 OR daily_volume > 0 OR block_volume > 0) AND {parlays}
        ORDER BY ticker
        """,
    ),
}


def convert(source: Path, target: Path, kind: str, day: date, include_parlays: bool = False) -> int:
    """Convert one downloaded JSON file (plain or gzipped) to parquet and return the number of rows written.

    Rows stamped outside the file's own Eastern trading day are dropped: the source repeats one hour when the clocks
    go forward, and that hour is also in the next day's file.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".tmp")
    query = _KINDS[kind][1].replace("{parlays}", "TRUE" if include_parlays else "ticker_name NOT LIKE 'KXMVE%'")
    params = [str(source), day.isoformat()] if kind == "trades" else [str(source)]
    con = duckdb.connect()
    try:
        con.execute(f"SET temp_directory = '{target.parent / '.spill'}'")
        con.execute(f"COPY ({query}) TO '{partial}' (FORMAT parquet, COMPRESSION zstd)", params)
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{partial}')").fetchone()[0]
    finally:
        con.close()
    partial.replace(target)
    return rows


class KalshiPublicTapeIndexer(Indexer):
    """Downloads Kalshi's public daily files and stores them as parquet. Days already stored are skipped."""

    def __init__(
        self,
        start: date | None = None,
        end: date | None = None,
        kinds: tuple[str, ...] = ("trades", "markets"),
        include_parlays: bool = False,
        tape_dir: Path | str = TAPE_DIR,
    ):
        super().__init__(
            name="kalshi_public_tape",
            description="Downloads Kalshi's public daily trade and market files (no API key needed)",
        )
        self.start = start
        self.end = end
        self.kinds = kinds
        self.include_parlays = include_parlays
        self.tape_dir = Path(tape_dir)

    def path(self, kind: str, day: date) -> Path:
        return self.tape_dir / kind / f"{day.isoformat()}.parquet"

    def stored_days(self, kind: str) -> list[date]:
        return sorted(date.fromisoformat(f.stem) for f in (self.tape_dir / kind).glob("????-??-??.parquet"))

    def run(self) -> None:
        end = self.end or datetime.now(timezone.utc).date()
        with httpx.Client(base_url=PUBLIC_BUCKET, timeout=60.0) as client:
            for kind in self.kinds:
                stored = set(self.stored_days(kind))
                start = self.start or (max(stored) if stored else end - timedelta(days=DEFAULT_DAYS))
                todo = [(day, key) for day, key in self._list_days(client, kind, start, end) if day not in stored]
                rows = 0
                for day, key in tqdm(todo, desc=f"Kalshi {kind} {start} to {end}", unit="day"):
                    source = self.tape_dir / kind / Path(key).name
                    try:
                        self._download(client, key, source)
                        rows += convert(source, self.path(kind, day), kind, day, self.include_parlays)
                    finally:
                        source.unlink(missing_ok=True)
                print(f"{kind}: {len(todo)} new days, {rows:,} rows in {self.tape_dir / kind}")

    def _list_days(self, client: httpx.Client, kind: str, start: date, end: date) -> Iterator[tuple[date, str]]:
        """Yield (day, object key) for every published file of this kind between start and end, inclusive."""
        prefix = f"reporting/{_KINDS[kind][0]}_"
        params = {"list-type": "2", "prefix": prefix, "start-after": f"{prefix}{start.isoformat()}"}
        while True:
            root = ET.fromstring(self._get(client, params))
            ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
            for item in root.iter(f"{ns}Key"):
                stem, _, suffix = (item.text or "")[len(prefix) :].partition(".")
                if suffix not in ("json", "json.gz"):
                    continue
                day = date.fromisoformat(stem)
                if day > end:
                    return
                yield day, item.text
            token = root.findtext(f"{ns}NextContinuationToken")
            if not token:
                return
            params = {"list-type": "2", "prefix": prefix, "continuation-token": token}

    @retry_request()
    def _get(self, client: httpx.Client, params: dict) -> str:
        response = client.get("/", params=params)
        response.raise_for_status()
        return response.text

    @retry_request()
    def _download(self, client: httpx.Client, key: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Ask for the stored bytes as they are: the .gz files must not be unpacked on the way.
        with client.stream("GET", f"/{key}", headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            with target.open("wb") as out:
                for chunk in response.iter_raw():
                    out.write(chunk)
