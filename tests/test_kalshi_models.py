"""The Kalshi models must read both the current API format (dollar strings) and the one it replaced (integer cents)."""

from __future__ import annotations

from src.indexers.kalshi.models import Market, Trade

TRADE = {"trade_id": "t1", "ticker": "KXA-1", "created_time": "2026-12-20T10:00:00.12Z"}
MARKET = {"ticker": "KXA-1", "event_ticker": "KXA", "status": "active", "close_time": "2026-12-21T10:00:00Z"}


def test_trade_current_format():
    trade = Trade.from_dict(
        {
            **TRADE,
            "count_fp": "33.06",
            "yes_price_dollars": "0.5600",
            "no_price_dollars": "0.4400",
            "taker_outcome_side": "no",
        }
    )
    assert (trade.count, trade.yes_price, trade.no_price, trade.taker_side) == (33.06, 56, 44, "no")


def test_trade_old_format():
    trade = Trade.from_dict({**TRADE, "count": 5, "yes_price": 56, "no_price": 44, "taker_side": "yes"})
    assert (trade.count, trade.yes_price, trade.no_price, trade.taker_side) == (5, 56, 44, "yes")


def test_market_current_format():
    quotes = {"yes_bid_dollars": "0.0520", "yes_ask_dollars": "0.0700", "last_price_dollars": "0.0600"}
    market = Market.from_dict({**MARKET, **quotes, "volume_fp": "1200.00", "open_interest_fp": "10.50"})
    assert (market.yes_bid, market.yes_ask, market.last_price) == (5, 7, 6)
    assert (market.volume, market.open_interest, market.volume_24h) == (1200, 10.5, 0)
    assert isinstance(market.volume, int)


def test_market_old_format():
    market = Market.from_dict({**MARKET, "yes_bid": 5, "yes_ask": 7, "volume": 1200})
    assert (market.yes_bid, market.yes_ask, market.volume, market.last_price) == (5, 7, 1200, None)
