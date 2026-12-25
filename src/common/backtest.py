"""Backtest orders against Kalshi's public tape, counting only the fills the tape can prove.

The public tape has prints but no quotes, so "I would have traded at the last price" is a guess. Price-time priority
allows one safe statement instead: a resting order is certainly filled once a later trade prints *through* its price.
Fills at the limit price itself are never assumed. That keeps all of the adverse selection and none of the lucky fills.

Usage:
    orders = pd.DataFrame({
        "ticker": ["KXHIGHNY-26NOV03-B60.5"],
        "side": ["no"],                                  # "yes" or "no"
        "price": [0.62],                                 # limit price of that side, in dollars
        "t0": [pd.Timestamp("2026-11-03 14:00", tz="UTC")],   # decided
        "t1": [pd.Timestamp("2026-11-03 18:00", tz="UTC")],   # cancelled
    })
    result = backtest(orders)
    print(result.summary())

Optional order columns:
    event      cluster for the statistics (default: the ticker without its last part)
    size       contracts wanted (default 100)
    cap        most contracts to hold per market and side over all orders
    fee_rate   0.07 for takers (default), 0.0175 for makers in the few series that charge them, 0 for all other makers

A result means little until the statistics are clustered (markets of one event win and lose together), so `summary()`
reports the weaker of the event-clustered and the day-clustered t-statistic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

TAPE_DIR = Path("data/kalshi/public_tape")
TAKER_FEE = 0.07
MAKER_FEE = 0.0175
EASTERN = "America/New_York"

# A last trade this close to $1 or $0 settles the market. Checked against 10,749 official results: none was wrong.
_SETTLED_YES = 0.985
_SETTLED_NO = 0.015


@dataclass
class Backtest:
    """Filled orders with their profit, and the number of orders that were sent."""

    fills: pd.DataFrame
    n_orders: int
    days: int

    def summary(self) -> dict:
        f = self.fills
        if f.empty:
            return {"orders": self.n_orders, "fills": 0}
        by_event = clustered(f["profit"], f["event"])
        by_day = clustered(f["profit"], f["day"])
        weakest = max(by_event, by_day, key=lambda s: s["se"])
        event_profit = f.groupby("event")["profit"].sum().sort_values(ascending=False)
        without_top5 = f[~f["event"].isin(event_profit.index[:5])]["profit"]
        dollars = f["profit"] * f["contracts"]
        return {
            "orders": self.n_orders,
            "fills": len(f),
            "events": by_event["clusters"],
            "days": by_day["clusters"],
            "edge_cents": round(100 * by_event["mean"], 2),
            "t": round(weakest["t"], 2),
            "edge_cents_without_best_5_events": round(100 * float(without_top5.mean()), 2)
            if len(without_top5)
            else None,
            "average_price": round(float(f["price"].mean()), 3),
            "losing_events": int((event_profit < 0).sum()),
            "unsettled_share": round(float((~f["settled"]).mean()), 3),
            "contracts_per_day": round(float(f["contracts"].sum()) / self.days, 1),
            "dollars_per_day": round(float(dollars.sum()) / self.days, 2),
            "worst_day_dollars": round(float(dollars.groupby(f["day"]).sum().min()), 2),
        }

    def by(self, key) -> pd.DataFrame:
        """Fills, edge in cents and dollars per group. `key` is a column of `fills` or a function of it."""
        f = self.fills.assign(dollars=self.fills["profit"] * self.fills["contracts"])
        groups = f.groupby(key(f) if callable(key) else key)
        edge = (100 * groups["profit"].mean()).round(2)
        return pd.DataFrame({"fills": groups.size(), "edge_cents": edge, "dollars": groups["dollars"].sum().round()})


def clustered(values, clusters) -> dict:
    """Mean with a cluster-robust standard error."""
    x = pd.Series(np.asarray(values, dtype=float))
    mean = x.mean()
    sums = (x - mean).groupby(np.asarray(clusters)).sum()
    n = len(sums)
    se = float(np.sqrt((sums**2).sum() * n / max(n - 1, 1)) / len(x))
    return {"mean": float(mean), "se": se, "t": float(mean / se) if se > 0 else float("nan"), "clusters": n}


def tape_files(start: date, end: date | None = None, tape_dir: Path | str = TAPE_DIR) -> list[str]:
    """Stored trade files from `start` to `end` (default: the newest), inclusive. A gap in between is an error."""
    stored = {date.fromisoformat(p.stem): str(p) for p in (Path(tape_dir) / "trades").glob("????-??-??.parquet")}
    newest = max(stored, default=start)
    end = min(end or newest, newest)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    missing = [day for day in days if day not in stored]
    if missing or not days:
        gap = f"{missing[0]} and {len(missing) - 1} more days" if missing else f"every day from {start}"
        raise FileNotFoundError(
            f"The tape in {tape_dir} lacks {gap}. Get them with scripts/download_tape.py --start {start}"
        )
    return [stored[day] for day in days]


def _connect(orders: pd.DataFrame, files: list[str]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.register("orders", orders)
    names = ", ".join(f"'{f}'" for f in files)
    con.execute(f"CREATE VIEW prints AS SELECT * FROM read_parquet([{names}])")
    return con


_FILLS = """
    SELECT o.id, min(p.created_time) AS filled_at, sum(p.contracts)::DOUBLE AS through
    FROM orders o JOIN prints p ON p.ticker = o.ticker AND p.created_time > o.live_from AND p.created_time <= o.t1
    WHERE (o.side = 'yes' AND p.yes_price < o.yes_limit) OR (o.side = 'no' AND p.yes_price > o.yes_limit)
    GROUP BY o.id
"""

# Last trade per market. Trades of one second share a timestamp, so take the one furthest from 50 cents.
_LAST_PRICE = """
    SELECT ticker, arg_max(yes_price, (created_time, abs(yes_price - 0.5)))::DOUBLE AS last_price
    FROM prints WHERE ticker IN (SELECT DISTINCT ticker FROM orders) GROUP BY ticker
"""


def backtest(
    orders: pd.DataFrame,
    tape_dir: Path | str = TAPE_DIR,
    latency_s: float = 2.0,
    participation: float = 0.25,
    results: dict[str, float] | None = None,
) -> Backtest:
    """Simulate resting (or marketable) limit orders and hold every fill to settlement.

    Args:
        orders: One row per order, see the module docstring.
        tape_dir: Folder written by KalshiPublicTapeIndexer.
        latency_s: Seconds between the decision and the order being live. Trades in between cannot fill it.
        participation: Largest share of the contracts that printed through the limit that we claim to have traded.
        results: Official payout of YES in dollars per ticker, if known. Other markets settle on their last trade:
            1 or 0 when it is within 1.5 cents of either, otherwise the last price itself (`settled` is then False).
    """
    o = orders.reset_index(drop=True).copy()
    missing = {"ticker", "side", "price", "t0", "t1"} - set(o.columns)
    if missing:
        raise ValueError(f"orders lack the columns {sorted(missing)}")
    if o.empty:
        return Backtest(o, 0, 0)
    if not o["side"].isin(["yes", "no"]).all():
        raise ValueError("side must be 'yes' or 'no'")

    o["id"] = np.arange(len(o))
    o["t0"], o["t1"] = pd.to_datetime(o["t0"], utc=True), pd.to_datetime(o["t1"], utc=True)
    o["live_from"] = o["t0"] + pd.Timedelta(seconds=latency_s)
    o["yes_limit"] = np.where(o["side"] == "yes", o["price"], 1 - o["price"]).round(4)
    for column, default in {"size": 100.0, "cap": np.inf, "fee_rate": TAKER_FEE}.items():
        if column not in o:
            o[column] = default
    if "event" not in o:
        o["event"] = o["ticker"].str.rsplit("-", n=1).str[0]
    o["day"] = o["t0"].dt.tz_convert(EASTERN).dt.date
    first, last = o["day"].min(), o["t1"].max().tz_convert(EASTERN).date()
    days = (o["day"].max() - first).days + 1

    # Settlement looks at every stored day after the first decision, fills only at the days the orders were alive.
    con = _connect(o[["id", "ticker", "side", "yes_limit", "live_from", "t1"]], tape_files(first, last, tape_dir))
    fills = con.execute(_FILLS).df()
    con.close()
    con = _connect(o[["ticker"]], tape_files(first, None, tape_dir))
    last_price = con.execute(_LAST_PRICE).df().set_index("ticker")["last_price"]
    con.close()

    f = o.merge(fills, on="id").sort_values(["ticker", "side", "filled_at", "id"], kind="stable")
    f["contracts"] = np.minimum(f["size"], participation * f["through"])
    held_before = f.groupby(["ticker", "side"])["contracts"].cumsum() - f["contracts"]
    f["contracts"] = np.clip(f["cap"] - held_before, 0, f["contracts"])
    f = f[f["contracts"] > 0].reset_index(drop=True)

    payout = f["ticker"].map(last_price)
    payout = payout.mask(payout >= _SETTLED_YES, 1.0).mask(payout <= _SETTLED_NO, 0.0)
    payout = f["ticker"].map(results or {}).astype(float).fillna(payout)
    f["settled"] = payout.isin([0.0, 1.0]) | f["ticker"].isin(results or {})
    f["payout"] = np.where(f["side"] == "yes", payout, 1 - payout)
    f["fee"] = f["fee_rate"] * f["price"] * (1 - f["price"])
    f["profit"] = f["payout"] - f["price"] - f["fee"]
    return Backtest(f.drop(columns=["id", "live_from", "yes_limit"]), len(o), days)
