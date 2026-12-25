import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Union


def parse_datetime(val: str) -> datetime:
    val = val.replace("Z", "+00:00")
    # Normalize microseconds to 6 digits
    match = re.match(r"(.+\.\d+)(\+.+)", val)
    if match:
        base, tz = match.groups()
        parts = base.split(".")
        if len(parts) == 2:
            micros = parts[1].ljust(6, "0")[:6]
            val = f"{parts[0]}.{micros}{tz}"
    return datetime.fromisoformat(val)


def parse_cents(data: dict, field: str) -> Optional[int]:
    """Read a price in whole cents from the current API format ("yes_bid_dollars": "0.5600") or the old one ("yes_bid": 56)."""
    dollars = data.get(f"{field}_dollars")
    return data.get(field) if dollars in (None, "") else round(float(dollars) * 100)


def parse_contracts(data: dict, field: str) -> Union[int, float]:
    """Read a contract count from the current API format ("volume_fp": "12.50") or the old one ("volume": 12)."""
    count = data.get(f"{field}_fp")
    if count in (None, ""):
        return data.get(field, 0)
    count = float(count)
    return int(count) if count.is_integer() else count


@dataclass
class Trade:
    trade_id: str
    ticker: str
    count: Union[int, float]
    yes_price: int
    no_price: int
    taker_side: str
    created_time: datetime

    @classmethod
    def from_dict(cls, data: dict) -> "Trade":
        return cls(
            trade_id=data["trade_id"],
            ticker=data["ticker"],
            count=parse_contracts(data, "count"),
            yes_price=parse_cents(data, "yes_price"),
            no_price=parse_cents(data, "no_price"),
            taker_side=data.get("taker_outcome_side") or data["taker_side"],
            created_time=parse_datetime(data["created_time"]),
        )


@dataclass
class Market:
    ticker: str
    event_ticker: str
    market_type: str
    title: str
    yes_sub_title: str
    no_sub_title: str
    status: str
    yes_bid: Optional[int]
    yes_ask: Optional[int]
    no_bid: Optional[int]
    no_ask: Optional[int]
    last_price: Optional[int]
    volume: Union[int, float]
    volume_24h: Union[int, float]
    open_interest: Union[int, float]
    result: str
    created_time: Optional[datetime]
    open_time: Optional[datetime]
    close_time: Optional[datetime]

    @classmethod
    def from_dict(cls, data: dict) -> "Market":
        def parse_time(val: Optional[str]) -> Optional[datetime]:
            if not val:
                return None
            return parse_datetime(val)

        return cls(
            ticker=data["ticker"],
            event_ticker=data["event_ticker"],
            market_type=data.get("market_type", "binary"),
            title=data.get("title", ""),
            yes_sub_title=data.get("yes_sub_title", ""),
            no_sub_title=data.get("no_sub_title", ""),
            status=data["status"],
            yes_bid=parse_cents(data, "yes_bid"),
            yes_ask=parse_cents(data, "yes_ask"),
            no_bid=parse_cents(data, "no_bid"),
            no_ask=parse_cents(data, "no_ask"),
            last_price=parse_cents(data, "last_price"),
            volume=parse_contracts(data, "volume"),
            volume_24h=parse_contracts(data, "volume_24h"),
            open_interest=parse_contracts(data, "open_interest"),
            result=data.get("result", ""),
            created_time=parse_time(data.get("created_time")),
            open_time=parse_time(data.get("open_time")),
            close_time=parse_time(data.get("close_time")),
        )
