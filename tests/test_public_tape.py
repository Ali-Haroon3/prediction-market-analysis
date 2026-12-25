"""Tests for the public tape indexer, with a fake bucket instead of the network."""

from __future__ import annotations

import gzip
import json
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from src.indexers.kalshi import public_tape
from src.indexers.kalshi.public_tape import KalshiPublicTapeIndexer, convert


def _trade(ticker: str, time: str, price: float, contracts) -> dict:
    return {
        "ticker_name": ticker,
        "report_ticker": ticker.split("-")[0],
        "date": time[:10],
        "create_ts": time,
        "contracts_traded": contracts,
        "price": price,
    }


# 2026-03-08 is the day the clocks go forward: 04:30 UTC on the 9th is already the next Eastern day.
TRADES = [
    _trade("KXB-26MAR08-T1", "2026-03-08T20:00:00Z", 0.4, "12.50"),
    _trade("KXA-26MAR08-T1", "2026-03-08T21:00:00Z", 0.052, 3),
    _trade("KXA-26MAR08-T1", "2026-03-08T19:00:00.123456Z", 0.06, 1),
    _trade("KXMVE-PARLAY", "2026-03-08T19:00:00Z", 0.2, 5),
    _trade("KXA-26MAR08-T1", "2026-03-09T04:30:00Z", 0.07, 1),
]


@pytest.mark.parametrize("name", ["day.json", "day.json.gz"])
def test_convert_sorts_and_drops_other_days_and_parlays(tmp_path: Path, name: str):
    source, target = tmp_path / name, tmp_path / "out" / "2026-03-08.parquet"
    data = json.dumps(TRADES).encode()
    source.write_bytes(gzip.compress(data) if name.endswith("gz") else data)

    assert convert(source, target, "trades", date(2026, 3, 8)) == 3
    df = pd.read_parquet(target)
    assert list(df.columns) == ["ticker", "series", "created_time", "yes_price", "contracts"]
    assert df["ticker"].tolist() == ["KXA-26MAR08-T1", "KXA-26MAR08-T1", "KXB-26MAR08-T1"]
    assert df["yes_price"].astype(float).tolist() == [0.06, 0.052, 0.4]
    assert df["contracts"].astype(float).tolist() == [1, 3, 12.5]
    assert df["created_time"].iloc[0] == pd.Timestamp("2026-03-08 19:00:00.123456", tz="UTC")
    assert convert(source, target, "trades", date(2026, 3, 8), include_parlays=True) == 4


def test_convert_markets_keeps_only_live_ones(tmp_path: Path):
    row = {"date": "2026-10-20", "report_ticker": "KXA", "status": "active", "block_volume": 0, "high": 46, "low": 40}
    rows = [
        {**row, "ticker_name": "KXA-2", "open_interest": "6859.11", "daily_volume": "0.00"},
        {**row, "ticker_name": "KXA-1", "open_interest": 0, "daily_volume": 12},
        {**row, "ticker_name": "KXA-3", "open_interest": 0, "daily_volume": 0},
    ]
    source = tmp_path / "day.json"
    source.write_text(json.dumps(rows))
    assert convert(source, tmp_path / "out.parquet", "markets", date(2026, 10, 20)) == 2
    df = pd.read_parquet(tmp_path / "out.parquet")
    assert df["ticker"].tolist() == ["KXA-1", "KXA-2"]
    assert df["volume"].astype(float).tolist() == [12, 0]


def test_run_downloads_each_day_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    files = {
        "reporting/trade_data_2026-03-07.json": b"[]",
        "reporting/trade_data_2026-03-08.json.gz": gzip.compress(json.dumps(TRADES).encode()),
        "reporting/trade_data_2026-03-08.json.backup": b"not json",
        "reporting/trade_data_2026-03-09.json": b"[]",
    }
    downloads: list[str] = []

    def bucket(request: httpx.Request) -> httpx.Response:
        key = request.url.path.lstrip("/")
        if key:
            downloads.append(key)
            return httpx.Response(200, stream=httpx.ByteStream(files[key]))
        params = request.url.params
        names = sorted(k for k in files if k > params.get("start-after", ""))
        if "continuation-token" in params:  # second page
            names, token = names[1:], ""
        else:
            names, token = names[:1], "<NextContinuationToken>more</NextContinuationToken>"
        items = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in names)
        ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
        return httpx.Response(200, text=f"<ListBucketResult {ns}>{items}{token}</ListBucketResult>")

    real_client = httpx.Client
    monkeypatch.setattr(
        public_tape.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(bucket), **kw)
    )
    indexer = KalshiPublicTapeIndexer(date(2026, 3, 7), date(2026, 3, 8), kinds=("trades",), tape_dir=tmp_path)
    indexer.run()
    indexer.run()

    assert downloads == ["reporting/trade_data_2026-03-07.json", "reporting/trade_data_2026-03-08.json.gz"]
    assert indexer.stored_days("trades") == [date(2026, 3, 7), date(2026, 3, 8)]
    assert len(pd.read_parquet(indexer.path("trades", date(2026, 3, 8)))) == 3
    assert not list(tmp_path.rglob("*.json*"))  # downloads are removed after conversion
