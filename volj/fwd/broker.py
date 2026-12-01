"""Broker boundary: the only module that talks to Alpaca (paper trading + market data)."""

import logging
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.data.enums import OptionsFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import (OptionBarsRequest, OptionLatestQuoteRequest, StockBarsRequest,
                                  StockLatestTradeRequest)
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import (AssetStatus, OrderClass, OrderSide, OrderType, TimeInForce)
from alpaca.trading.requests import (GetCalendarRequest, GetOptionContractsRequest,
                                     LimitOrderRequest, MarketOrderRequest, OptionLegRequest)

from volj.alpaca_check import _daily_closes

ET = ZoneInfo("America/New_York")
log = logging.getLogger(__name__)

# Alpaca mleg limit_price: positive = debit (we pay), negative = credit (we receive).
# Evidence: alpaca-py 0.45.0 alpaca/trading/requests.py, OrderRequest/LimitOrderRequest
# docstrings: "For the mleg order class, this is specified such that a positive value
# indicates a debit (representing a cost or payment to be made) while a negative value
# signifies a credit (reflecting an amount to be received)."
# UNVERIFIED live: the docs page options-level-3-trading never states the sign (all its
# examples use positive prices, including an iron condor); verify with one far-from-market
# paper order before any trading.
EXPECTED_CREDIT_SIGN = -1


MAX_SYMBOLS = 100  # Alpaca caps comma-separated symbol lists (latest quotes, bars) at 100 per request


def chunks(items: list, n: int = MAX_SYMBOLS) -> list[list]:
    return [items[i:i + n] for i in range(0, len(items), n)]


def signed_position_qty(p) -> float:
    """Position qty signed from its side (short -> negative), correct whatever sign Alpaca's qty carries."""
    side = str(getattr(p.side, "value", p.side)).lower()
    q = abs(float(p.qty))
    return -q if side == "short" else q


class DuplicateOrder(Exception):
    """The broker rejected a client_order_id it has already seen (deterministic ids => rerun guard)."""


def _is_duplicate(err: APIError) -> bool:
    return err.status_code in (409, 422) and "client_order_id" in str(err).lower()


@dataclass(frozen=True)
class Session:
    open: datetime
    close: datetime


@dataclass(frozen=True)
class Account:
    equity: float
    options_bp: float
    is_paper: bool


@dataclass(frozen=True)
class Contract:
    symbol: str
    expiry: date
    strike: float
    kind: Literal["call", "put"]


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float


@dataclass(frozen=True)
class Leg:
    symbol: str
    side: Literal["buy", "sell"]
    ratio: int = 1


@dataclass(frozen=True)
class OrderState:
    status: str  # Alpaca order status strings: new, partially_filled, filled, canceled, expired, rejected
    filled_qty: int
    # Non-negative magnitude (per-spread price for multi-leg orders); callers infer
    # credit/debit from the order they placed, never from the sign.
    filled_avg_price: float | None


@runtime_checkable
class Broker(Protocol):
    def now(self) -> datetime: ...
    def session(self, day: date) -> Session | None: ...
    def sessions(self, start: date, end: date) -> list[date]: ...
    def account(self) -> Account: ...
    def spy_price(self) -> float: ...
    def list_contracts(self, expiry_gte: date, expiry_lte: date, strike_gte: float,
                       strike_lte: float) -> list[Contract]: ...
    def quotes(self, symbols: list[str]) -> dict[str, Quote]: ...
    def submit_mleg(self, legs: list[Leg], qty: int, net_credit: float | None,
                    client_order_id: str) -> str: ...
    def submit_stock(self, qty: int, client_order_id: str) -> str: ...
    def order(self, order_id: str) -> OrderState:
        """filled_avg_price is always a non-negative magnitude (or None if unfilled)."""
        ...
    def cancel(self, order_id: str) -> None: ...
    def order_by_client_id(self, client_order_id: str) -> tuple[str, OrderState] | None:
        """The (id, state) of an already-submitted order with this client_order_id, else None."""
        ...
    def positions(self) -> dict[str, float]: ...
    def daily_bars(self, symbols: list[str], start: date, end: date) -> dict[str, pd.Series]: ...
    def sleep_until(self, t: datetime) -> None: ...


def alpaca_mleg_request(legs: list[Leg], qty: int, net_credit: float | None,
                        client_order_id: str):
    """Pure builder of the alpaca-py multi-leg request (limit if net_credit given, else market).

    net_credit > 0 means we receive; it is translated to Alpaca's sign convention.
    """
    alp_legs = [OptionLegRequest(symbol=lg.symbol, ratio_qty=lg.ratio,
                                 side=OrderSide.BUY if lg.side == "buy" else OrderSide.SELL)
                for lg in legs]
    common = dict(qty=qty, order_class=OrderClass.MLEG, time_in_force=TimeInForce.DAY,
                  legs=alp_legs, client_order_id=client_order_id)
    if net_credit is None:
        return MarketOrderRequest(type=OrderType.MARKET, **common)
    return LimitOrderRequest(type=OrderType.LIMIT,
                             limit_price=round(EXPECTED_CREDIT_SIGN * net_credit, 2), **common)


def order_state_from_alpaca(o) -> OrderState:
    """Convert an alpaca Order; multi-leg fill prices may be signed (credit < 0), so abs()."""
    price = o.filled_avg_price
    if price is not None:
        price = float(price)
        if getattr(o.order_class, "value", o.order_class) == "mleg":
            price = abs(price)
    return OrderState(status=getattr(o.status, "value", str(o.status)),
                      filled_qty=int(float(o.filled_qty or 0)), filled_avg_price=price)


class AlpacaBroker:
    """Alpaca paper-trading adapter. Quotes use the indicative feed (no OPRA access)."""

    def __init__(self, keys: tuple[str, str]):
        self._trading = TradingClient(*keys, paper=True)
        self._opt = OptionHistoricalDataClient(*keys)
        self._stock = StockHistoricalDataClient(*keys)

    def now(self) -> datetime:
        return datetime.now(ET)

    def _et(self, dt: datetime) -> datetime:
        return dt.replace(tzinfo=ET) if dt.tzinfo is None else dt.astimezone(ET)

    def session(self, day: date) -> Session | None:
        cal = self._trading.get_calendar(GetCalendarRequest(start=day, end=day))
        for c in cal:
            if c.date == day:
                return Session(self._et(c.open), self._et(c.close))
        return None

    def sessions(self, start: date, end: date) -> list[date]:
        cal = self._trading.get_calendar(GetCalendarRequest(start=start, end=end))
        return sorted(c.date for c in cal)

    def account(self) -> Account:
        a = self._trading.get_account()
        bp = a.options_buying_power
        return Account(equity=float(a.equity), options_bp=float(bp if bp is not None else 0.0),
                       is_paper="paper-api" in str(self._trading._base_url))

    def spy_price(self) -> float:
        t = self._stock.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols="SPY"))
        return float(t["SPY"].price)

    def list_contracts(self, expiry_gte: date, expiry_lte: date, strike_gte: float,
                       strike_lte: float) -> list[Contract]:
        out: list[Contract] = []
        token = None
        while True:
            resp = self._trading.get_option_contracts(GetOptionContractsRequest(
                underlying_symbols=["SPY"], status=AssetStatus.ACTIVE,
                expiration_date_gte=expiry_gte, expiration_date_lte=expiry_lte,
                strike_price_gte=f"{strike_gte:.2f}", strike_price_lte=f"{strike_lte:.2f}",
                limit=1000, page_token=token))
            for c in resp.option_contracts:
                kind = getattr(c.type, "value", c.type)
                out.append(Contract(c.symbol, c.expiration_date, float(c.strike_price), kind))
            token = resp.next_page_token
            if not token:
                return out

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        if not symbols:
            return {}
        out: dict[str, Quote] = {}
        for part in chunks(symbols):
            raw = self._opt.get_option_latest_quote(
                OptionLatestQuoteRequest(symbol_or_symbols=part, feed=OptionsFeed.INDICATIVE))
            for s, q in raw.items():
                try:
                    bid, ask = float(q.bid_price), float(q.ask_price)
                except (TypeError, ValueError):
                    continue  # missing/non-numeric side: treat symbol as absent
                if bid != bid or ask != ask:  # NaN
                    continue
                out[s] = Quote(bid, ask)
        return out

    def submit_mleg(self, legs: list[Leg], qty: int, net_credit: float | None,
                    client_order_id: str) -> str:
        return self._submit(alpaca_mleg_request(legs, qty, net_credit, client_order_id))

    def _submit(self, req) -> str:
        try:
            return str(self._trading.submit_order(req).id)
        except APIError as err:
            if _is_duplicate(err):
                raise DuplicateOrder(str(err)) from err
            raise

    def submit_stock(self, qty: int, client_order_id: str) -> str:
        return self._submit(MarketOrderRequest(
            symbol="SPY", qty=abs(qty), side=OrderSide.BUY if qty > 0 else OrderSide.SELL,
            type=OrderType.MARKET, time_in_force=TimeInForce.DAY, client_order_id=client_order_id))

    def order(self, order_id: str) -> OrderState:
        return order_state_from_alpaca(self._trading.get_order_by_id(order_id))

    def order_by_client_id(self, client_order_id: str) -> tuple[str, OrderState] | None:
        try:
            o = self._trading.get_order_by_client_id(client_order_id)
        except APIError as err:
            if err.status_code == 404:
                return None
            raise
        return str(o.id), order_state_from_alpaca(o)

    def cancel(self, order_id: str) -> None:
        """Cancel; tolerates the race where the order already filled/canceled (404/422)."""
        try:
            self._trading.cancel_order_by_id(order_id)
        except APIError as err:
            if err.status_code not in (404, 422):
                raise
            log.warning("cancel %s ignored (already done?): %s", order_id, err)

    def positions(self) -> dict[str, float]:
        return {p.symbol: signed_position_qty(p) for p in self._trading.get_all_positions()}

    def daily_bars(self, symbols: list[str], start: date, end: date) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        stocks = [s for s in symbols if len(s) <= 6]
        opts = [s for s in symbols if len(s) > 6]
        s0, s1 = datetime.combine(start, datetime.min.time()), datetime.combine(end, datetime.max.time())
        for part in chunks(stocks):
            bars = self._stock.get_stock_bars(StockBarsRequest(
                symbol_or_symbols=part, timeframe=TimeFrame.Day, start=s0, end=s1,
                adjustment="raw"))
            out.update({s: _daily_closes(bars, s) for s in part})
        for part in chunks(opts):
            bars = self._opt.get_option_bars(OptionBarsRequest(
                symbol_or_symbols=part, timeframe=TimeFrame.Day, start=s0, end=s1))
            out.update({s: _daily_closes(bars, s) for s in part})
        return out

    def sleep_until(self, t: datetime) -> None:
        while (left := (t - self.now()).total_seconds()) > 0:
            time.sleep(min(left, 30.0))
