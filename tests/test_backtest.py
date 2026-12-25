"""Tests for the backtest engine: fills must follow price-time priority and nothing else."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common.backtest import backtest, clustered

T0 = pd.Timestamp("2026-10-20 14:00:00", tz="UTC")


def _at(seconds: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=seconds)


@pytest.fixture()
def tape(tmp_path: Path) -> Path:
    """Two trading days. Market A settles YES, B settles NO, C is still open at 40 cents."""
    day1 = [
        ("EV-1-A", _at(1), 0.60, 400),
        ("EV-1-A", _at(10), 0.55, 400),
        ("EV-1-A", _at(20), 0.54, 80),
        ("EV-1-A", _at(30), 0.53, 40),
        ("EV-1-B", _at(15), 0.30, 1000),
        ("EV-1-B", _at(25), 0.36, 1000),
        ("EV-2-C", _at(12), 0.45, 1000),
    ]
    day2 = [("EV-1-A", _at(86400), 0.99, 10), ("EV-1-B", _at(86400), 0.01, 10), ("EV-2-C", _at(86400), 0.40, 10)]
    (tmp_path / "trades").mkdir()
    for name, rows in {"2026-10-20": day1, "2026-10-21": day2}.items():
        df = pd.DataFrame(rows, columns=["ticker", "created_time", "yes_price", "contracts"])
        df.assign(series="EV").to_parquet(tmp_path / "trades" / f"{name}.parquet")
    return tmp_path


def _order(ticker: str, side: str, price: float, **extra) -> dict:
    return {"ticker": ticker, "side": side, "price": price, "t0": T0, "t1": _at(60), "fee_rate": 0.0, **extra}


def test_yes_order_fills_only_when_a_trade_prints_below_it(tape: Path):
    fills = backtest(pd.DataFrame([_order("EV-1-A", "yes", 0.54)]), tape).fills
    assert fills["filled_at"].tolist() == [_at(30)]  # the print at 54 cents itself is not a fill
    assert fills["contracts"].tolist() == [10]  # a quarter of the 40 contracts below 54 cents
    assert fills["profit"].iloc[0] == pytest.approx(0.46)


def test_no_order_fills_only_when_a_trade_prints_above_it(tape: Path):
    orders = pd.DataFrame([_order("EV-1-B", "no", 0.65), _order("EV-1-B", "no", 0.64)])
    result = backtest(orders, tape)
    assert result.fills["price"].tolist() == [0.65]  # 1 - 0.65 = 35 cents, printed through at 36; 36 itself is no fill
    assert result.fills["profit"].iloc[0] == pytest.approx(0.35)
    assert result.n_orders == 2


def test_latency_and_cancel_time_bound_the_fill(tape: Path):
    orders = pd.DataFrame([_order("EV-1-A", "yes", 0.60)])
    assert backtest(orders, tape, latency_s=0).fills["filled_at"].iloc[0] == _at(10)
    assert backtest(orders, tape, latency_s=15).fills["filled_at"].iloc[0] == _at(20)
    assert backtest(orders.assign(t1=_at(9)), tape).fills.empty


def test_cap_limits_the_position_across_orders(tape: Path):
    orders = pd.DataFrame([_order("EV-1-A", "yes", 0.60, cap=120), _order("EV-1-A", "yes", 0.59, cap=120)])
    fills = backtest(orders, tape).fills
    assert fills["contracts"].tolist() == [100, 20]


def test_fees_and_settlement(tape: Path):
    orders = pd.DataFrame([_order("EV-1-A", "yes", 0.60, fee_rate=0.07), _order("EV-2-C", "no", 0.56)])
    fills = backtest(orders, tape).fills.set_index("ticker")
    assert fills.loc["EV-1-A", "profit"] == pytest.approx(0.40 - 0.07 * 0.6 * 0.4)
    assert not fills.loc["EV-2-C", "settled"]  # still open: marked at its last trade
    assert fills.loc["EV-2-C", "profit"] == pytest.approx(0.60 - 0.56)
    official = backtest(orders, tape, results={"EV-2-C": 1.0}).fills.set_index("ticker")
    assert official.loc["EV-2-C", "settled"]
    assert official.loc["EV-2-C", "profit"] == pytest.approx(-0.56)


def test_summary_and_groups(tape: Path):
    orders = pd.DataFrame([_order("EV-1-A", "yes", 0.60), _order("EV-1-B", "no", 0.65), _order("EV-2-C", "yes", 0.10)])
    result = backtest(orders, tape)
    summary = result.summary()
    assert (summary["orders"], summary["fills"], summary["events"]) == (3, 2, 1)
    assert summary["edge_cents"] == pytest.approx(37.5)
    assert result.by("side")["fills"].to_dict() == {"no": 1, "yes": 1}


def test_no_fills_and_bad_input(tape: Path):
    assert backtest(pd.DataFrame([_order("EV-1-A", "yes", 0.10)]), tape).summary() == {"orders": 1, "fills": 0}
    with pytest.raises(ValueError, match="t1"):
        backtest(pd.DataFrame([_order("EV-1-A", "yes", 0.10)]).drop(columns="t1"), tape)
    with pytest.raises(ValueError, match="side"):
        backtest(pd.DataFrame([_order("EV-1-A", "buy", 0.10)]), tape)


def test_missing_days_are_an_error_not_a_quiet_gap(tape: Path):
    early = pd.DataFrame([_order("EV-1-A", "yes", 0.60)]).assign(t0=T0 - pd.Timedelta(days=2))
    with pytest.raises(FileNotFoundError, match="2026-10-18"):
        backtest(early, tape)
    late = pd.DataFrame([_order("EV-1-A", "yes", 0.60)]).assign(t0=_at(9 * 86400), t1=_at(10 * 86400))
    with pytest.raises(FileNotFoundError, match="2026-10-29"):
        backtest(late, tape)


def test_clustered_errors_do_not_reward_repeated_trades_in_one_event():
    once = clustered([1.0, -0.5, 0.7], ["a", "b", "c"])
    repeated = clustered([1.0, -0.5, 0.7] * 50, ["a", "b", "c"] * 50)
    assert repeated["t"] == pytest.approx(once["t"])
    assert repeated["clusters"] == 3
