from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from tests.fwd_fakes import FakeBroker
from volj.fwd import broker as brk
from volj.fwd.broker import (AlpacaBroker, Broker, Leg, OrderState, Quote, Session,
                             EXPECTED_CREDIT_SIGN, alpaca_mleg_request)

ET = ZoneInfo("America/New_York")


def test_fake_broker_satisfies_protocol():
    assert isinstance(FakeBroker(), Broker)


def test_fake_records_mleg_and_partial_fill():
    b = FakeBroker(); b.fill_next = 3
    oid = b.submit_mleg([Leg("X", "sell")], qty=10, net_credit=2.5, client_order_id="as-2026-12-01")
    assert b.order(oid) == OrderState("partially_filled", 3, 2.5)
    assert b.positions() == {"X": -3.0}
    assert b.submitted[0]["client_order_id"] == "as-2026-12-01"
    b.cancel(oid)
    assert b.order(oid).status == "canceled" and b.order(oid).filled_qty == 3


def test_fake_full_none_stock_and_clock():
    b = FakeBroker()
    o1 = b.submit_stock(-5, "har-1")
    assert b.order(o1) == OrderState("filled", 5, 600.0) and b.positions() == {"SPY": -5.0}
    b.fill_next = "none"
    o2 = b.submit_mleg([Leg("A", "buy")], 2, 1.0, "x")
    assert b.order(o2) == OrderState("new", 0, None)
    t = datetime(2026, 12, 1, 15, 45, tzinfo=ET)
    b.sleep_until(t)
    assert b.now() == t
    b.calendar[date(2026, 12, 1)] = Session(t, t)
    assert b.sessions(date(2026, 11, 30), date(2026, 12, 2)) == [date(2026, 12, 1)]
    b.quote_map["A"] = Quote(1.0, 1.1)
    assert list(b.quotes(["A", "Z"])) == ["A"]


def test_alpaca_sign_convention():
    req = alpaca_mleg_request([Leg("A", "sell"), Leg("B", "buy")], qty=1, net_credit=2.5,
                              client_order_id="as-x")
    assert req.limit_price == EXPECTED_CREDIT_SIGN * 2.5
    assert req.client_order_id == "as-x" and len(req.legs) == 2
    assert [lg.side.value for lg in req.legs] == ["sell", "buy"]


def test_alpaca_market_mleg_has_no_price():
    req = alpaca_mleg_request([Leg("A", "sell"), Leg("B", "buy")], 1, None, "m")
    assert req.type.value == "market" and not hasattr(req, "limit_price")


class _FakeTrading:
    def __init__(self, *a, paper=True, **k):
        self._base_url = "https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets"

    def get_account(self):
        class A:
            equity = "1000"
            options_buying_power = "500"
        return A()


def test_alpaca_broker_reports_paper_and_non_paper(monkeypatch):
    monkeypatch.setattr(brk, "TradingClient", _FakeTrading)
    b = AlpacaBroker(("k", "s"))
    assert b.account().is_paper is True
    b._trading._base_url = "https://api.alpaca.markets"
    acct = b.account()
    assert acct.is_paper is False and acct.equity == 1000.0 and acct.options_bp == 500.0


def test_mleg_negative_fill_price_becomes_positive():
    from types import SimpleNamespace as NS
    o = NS(status=NS(value="filled"), filled_qty="3", filled_avg_price="-2.45",
           order_class=NS(value="mleg"))
    assert brk.order_state_from_alpaca(o) == OrderState("filled", 3, 2.45)
    o2 = NS(status="new", filled_qty=None, filled_avg_price=None, order_class="mleg")
    assert brk.order_state_from_alpaca(o2) == OrderState("new", 0, None)


def test_quotes_omit_none_bid(monkeypatch):
    from types import SimpleNamespace as NS
    b = AlpacaBroker.__new__(AlpacaBroker)
    raw = {"A": NS(bid_price=None, ask_price=1.0), "B": NS(bid_price=1.0, ask_price=1.2),
           "C": NS(bid_price="x", ask_price=1.0)}
    b._opt = NS(get_option_latest_quote=lambda req: raw)
    assert b.quotes(["A", "B", "C"]) == {"B": Quote(1.0, 1.2)}


def _api_error(code):
    from types import SimpleNamespace as NS
    from alpaca.common.exceptions import APIError
    return APIError("{}", NS(response=NS(status_code=code)))


def test_cancel_tolerates_already_done_race_only():
    from types import SimpleNamespace as NS
    b = AlpacaBroker.__new__(AlpacaBroker)

    def boom(code):
        def f(oid):
            raise _api_error(code)
        return f
    b._trading = NS(cancel_order_by_id=boom(422))
    b.cancel("oid")  # no raise
    b._trading = NS(cancel_order_by_id=boom(500))
    with pytest.raises(Exception):
        b.cancel("oid")


def test_fake_fill_on_poll_late_fill():
    b = FakeBroker(); b.fill_on_poll = (3, "full")
    oid = b.submit_mleg([Leg("X", "sell")], 2, 1.0, "c")
    assert b.order(oid).status == "new"
    assert b.order(oid).status == "new"
    assert b.order(oid) == OrderState("filled", 2, 1.0)
    assert b.positions() == {"X": -2.0}


def test_chunks_cap_at_100():
    from volj.fwd.broker import MAX_SYMBOLS, chunks
    assert MAX_SYMBOLS == 100
    assert chunks([], 100) == []
    parts = chunks([f"S{i}" for i in range(250)])
    assert [len(p) for p in parts] == [100, 100, 50]
    assert [x for p in parts for x in p] == [f"S{i}" for i in range(250)]
    assert [len(p) for p in chunks(list(range(100)))] == [100]


def test_quotes_chunks_requests_and_merges(monkeypatch):
    from types import SimpleNamespace as NS
    b = AlpacaBroker.__new__(AlpacaBroker)
    seen = []

    def latest(req):
        seen.append(list(req.symbol_or_symbols))
        return {s: NS(bid_price=1.0, ask_price=1.2) for s in req.symbol_or_symbols}
    b._opt = NS(get_option_latest_quote=latest)
    syms = [f"SPY261231C{i:08d}" for i in range(230)]
    out = b.quotes(syms)
    assert [len(p) for p in seen] == [100, 100, 30] and set(out) == set(syms)


def test_daily_bars_chunks_requests(monkeypatch):
    from types import SimpleNamespace as NS
    b = AlpacaBroker.__new__(AlpacaBroker)
    seen = {"stock": [], "opt": []}
    b._stock = NS(get_stock_bars=lambda req: seen["stock"].append(list(req.symbol_or_symbols)) or "s")
    b._opt = NS(get_option_bars=lambda req: seen["opt"].append(list(req.symbol_or_symbols)) or "o")
    monkeypatch.setattr(brk, "_daily_closes", lambda bars, s: pd.Series([1.0]))
    syms = ["SPY"] + [f"SPY261231C{i:08d}" for i in range(205)]
    out = b.daily_bars(syms, date(2026, 12, 1), date(2026, 12, 4))
    assert [len(p) for p in seen["opt"]] == [100, 100, 5] and seen["stock"] == [["SPY"]]
    assert set(out) == set(syms)


def test_positions_sign_comes_from_side():
    from types import SimpleNamespace as NS
    b = AlpacaBroker.__new__(AlpacaBroker)
    b._trading = NS(get_all_positions=lambda: [
        NS(symbol="SHORT_POS_QTY", qty="3", side=NS(value="short")),  # positive qty, short side
        NS(symbol="SHORT_NEG_QTY", qty="-4", side="short"),           # negative qty, short side
        NS(symbol="LONG", qty="2", side=NS(value="long")),
        NS(symbol="LONG_STR", qty="5", side="long")])
    assert b.positions() == {"SHORT_POS_QTY": -3.0, "SHORT_NEG_QTY": -4.0, "LONG": 2.0, "LONG_STR": 5.0}


def test_order_by_client_id_found_and_missing():
    from types import SimpleNamespace as NS
    b = AlpacaBroker.__new__(AlpacaBroker)
    o = NS(id="abc-1", status=NS(value="filled"), filled_qty="3", filled_avg_price="-2.45",
           order_class=NS(value="mleg"))
    b._trading = NS(get_order_by_client_id=lambda cid: o)
    assert b.order_by_client_id("as-x") == ("abc-1", OrderState("filled", 3, 2.45))

    def missing(cid):
        raise _api_error(404)
    b._trading = NS(get_order_by_client_id=missing)
    assert b.order_by_client_id("as-x") is None

    def boom(cid):
        raise _api_error(500)
    b._trading = NS(get_order_by_client_id=boom)
    with pytest.raises(Exception):
        b.order_by_client_id("as-x")


def test_fake_order_by_client_id():
    b = FakeBroker()
    assert b.order_by_client_id("c") is None
    oid = b.submit_mleg([Leg("X", "sell")], 2, 1.0, "c")
    assert b.order_by_client_id("c") == (oid, OrderState("filled", 2, 1.0))
