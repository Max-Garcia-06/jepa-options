"""In-memory Broker for tests: settable clock/calendar/account/spot/contracts/quotes."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

from volj.fwd.broker import Account, Contract, DuplicateOrder, Leg, OrderState, Quote, Session

ET = ZoneInfo("America/New_York")


class FakeBroker:
    def __init__(self, clock: datetime | None = None):
        self.clock = clock or datetime(2026, 12, 1, 15, 30, tzinfo=ET)
        self.calendar: dict[date, Session] = {}
        self._account = Account(equity=100_000.0, options_bp=50_000.0, is_paper=True)
        self.spot = 600.0
        self.contracts: list[Contract] = []
        self.quote_map: dict[str, Quote] = {}
        self.bars: dict[str, pd.Series] = {}
        self.fill: str | int = "full"       # default fill behavior: "full" | "none" | int
        self.fill_next: str | int | None = None  # one-shot override for the next order
        self.fill_on_poll: tuple[int, str | int] | None = None  # (n, fill): at the n-th order() call, fill lands
        self.submitted: list[dict] = []
        self._orders: dict[str, dict] = {}
        self._pos: dict[str, float] = {}
        self._client_ids: set[str] = set()

    # --- clock / calendar ---
    def now(self) -> datetime:
        return self.clock

    def session(self, day: date) -> Session | None:
        return self.calendar.get(day)

    def sessions(self, start: date, end: date) -> list[date]:
        return sorted(d for d in self.calendar if start <= d <= end)

    def sleep_until(self, t: datetime) -> None:
        if t > self.clock:
            self.clock = t

    # --- account / market data ---
    def account(self) -> Account:
        return self._account

    def set_account(self, equity: float, options_bp: float, is_paper: bool = True) -> None:
        self._account = Account(equity, options_bp, is_paper)

    def spy_price(self) -> float:
        return self.spot

    def list_contracts(self, expiry_gte, expiry_lte, strike_gte, strike_lte) -> list[Contract]:
        return [c for c in self.contracts
                if expiry_gte <= c.expiry <= expiry_lte and strike_gte <= c.strike <= strike_lte]

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        return {s: self.quote_map[s] for s in symbols if s in self.quote_map}

    def daily_bars(self, symbols, start, end) -> dict[str, pd.Series]:
        out = {}
        for s in symbols:
            if s in self.bars:
                b = self.bars[s]
                out[s] = b[(b.index >= pd.Timestamp(start)) & (b.index <= pd.Timestamp(end))]
        return out

    # --- orders ---
    def _take_fill(self):
        f = self.fill if self.fill_next is None else self.fill_next
        self.fill_next = None
        return f

    def _new_order(self, qty: int, price, effects: dict[str, float], rec: dict) -> str:
        if rec["client_order_id"] in self._client_ids:
            raise DuplicateOrder(f"client_order_id {rec['client_order_id']} must be unique")
        self._client_ids.add(rec["client_order_id"])
        oid = f"fake-{len(self.submitted) + 1}"
        self.submitted.append({"id": oid, **rec})
        self._orders[oid] = {"qty": qty, "fill": self._take_fill(), "price": price,
                             "effects": effects, "filled": 0, "canceled": False,
                             "polls": 0, "late": self.fill_on_poll}
        self.fill_on_poll = None
        if self._orders[oid]["late"] is None:
            self._apply_fill(self._orders[oid])
        return oid

    def _apply_fill(self, o: dict) -> None:
        f = o["fill"]
        n = o["qty"] if f == "full" else 0 if f == "none" else min(int(f), o["qty"])
        for sym, per_unit in o["effects"].items():
            self._pos[sym] = self._pos.get(sym, 0.0) + per_unit * (n - o["filled"])
            if self._pos[sym] == 0:
                del self._pos[sym]
        o["filled"] = n

    def submit_mleg(self, legs: list[Leg], qty: int, net_credit: float | None,
                    client_order_id: str) -> str:
        effects = {lg.symbol: (1 if lg.side == "buy" else -1) * lg.ratio for lg in legs}
        return self._new_order(qty, net_credit, effects, {
            "kind": "mleg", "legs": list(legs), "qty": qty, "net_credit": net_credit,
            "client_order_id": client_order_id})

    def submit_stock(self, qty: int, client_order_id: str) -> str:
        n = abs(qty)
        return self._new_order(n, self.spot, {"SPY": 1 if qty > 0 else -1}, {
            "kind": "stock", "qty": qty, "client_order_id": client_order_id})

    def order(self, order_id: str) -> OrderState:
        o = self._orders[order_id]
        o["polls"] += 1
        if o["late"] is not None and o["polls"] >= o["late"][0] and not o["canceled"]:
            o["fill"] = o["late"][1]
            o["late"] = None
            self._apply_fill(o)
        if o["filled"] >= o["qty"]:
            status = "filled"
        elif o["canceled"]:
            status = "canceled"
        elif o["filled"] > 0:
            status = "partially_filled"
        else:
            status = "new"
        price = None if o["filled"] == 0 or o["price"] is None else abs(o["price"])
        return OrderState(status, o["filled"], price)

    def order_by_client_id(self, client_order_id: str) -> tuple[str, OrderState] | None:
        for rec in self.submitted:
            if rec["client_order_id"] == client_order_id:
                return rec["id"], self.order(rec["id"])
        return None

    def cancel(self, order_id: str) -> None:
        o = self._orders[order_id]
        if o["filled"] < o["qty"]:
            o["canceled"] = True

    def positions(self) -> dict[str, float]:
        return dict(self._pos)
