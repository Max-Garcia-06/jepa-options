import json
from dataclasses import replace
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from tests.fwd_fakes import ET, FakeBroker
from volj.fwd.broker import Contract, Quote, Session
from volj.fwd.contracts import fly_delta, pick_fly
from volj.fwd.ledger import Ledger
from volj.fwd.run import run_day
from volj.fwd.signal import HarModel

TODAY = date(2026, 12, 1)
EXPIRY = date(2026, 12, 31)
MODEL = HarModel(0.0, (0.0, 0.0, 0.0), 0.04, 0.0)  # VIX 20 -> w = 1.0 -> 40 flies


def sym(k, kind, exp=EXPIRY):
    return f"SPY{exp:%y%m%d}{kind[0].upper()}{int(k * 1000):08d}"


def mk_broker(today=TODAY, hm=(15, 40)):
    b = FakeBroker(datetime(today.year, today.month, today.day, *hm, tzinfo=ET))
    d = date(2026, 10, 1)
    while d <= date(2027, 1, 31):
        if d.weekday() < 5:
            b.calendar[d] = Session(datetime(d.year, d.month, d.day, 9, 30, tzinfo=ET),
                                    datetime(d.year, d.month, d.day, 16, 0, tzinfo=ET))
        d += timedelta(days=1)
    b.set_account(100_000.0, 500_000.0)
    for k in range(540, 661):
        for kind in ("call", "put"):
            b.contracts.append(Contract(sym(k, kind), EXPIRY, float(k), kind))
    for c in b.contracts:
        wing = c.strike in (570.0, 630.0)
        b.quote_map[c.symbol] = Quote(1.9, 2.1) if wing else Quote(9.9, 10.1)
    return b


def mk_inputs(end=date(2026, 11, 30)):
    idx = pd.bdate_range(end=pd.Timestamp(end), periods=400)
    rng = np.random.default_rng(0)
    spx = pd.Series(4000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), idx)
    vix = pd.Series(20.0, idx)
    return lambda: (spx, vix)


@pytest.fixture
def env(tmp_path):
    b = mk_broker()
    led = Ledger(tmp_path / "led.db")
    notes: list[str] = []
    yield b, led, tmp_path, notes
    led.close()


def go(env, inputs=None, **kw):
    b, led, tmp, notes = env
    return run_day(b, led, MODEL, inputs or mk_inputs(), tmp / "out", "rev", notify=notes.append, **kw)


def entries(led):
    return {(r["book"], r["entry_date"]): (r["status"], r["reason"], r["contracts"])
            for r in led._db.execute("SELECT * FROM entries")}


def fly600(b):
    return pick_fly(b.contracts, EXPIRY, 600.0)


def test_normal_day_enters_both_books_and_hedges(env):
    b, led, tmp, _ = env
    s = go(env)
    assert s["status"] == "done"
    ids = [o["client_order_id"] for o in b.submitted if o["kind"] == "mleg"]
    assert ids == ["as-2026-12-01-open", "har-2026-12-01-open"]
    assert [o["qty"] for o in b.submitted if o["kind"] == "mleg"] == [10, 40]
    assert {t.book: t.contracts for t in led.open_tranches()} == {"always_short": 10, "har": 40}
    assert entries(led)[("har", "2026-12-01")][0] == "filled"
    assert led._db.execute("SELECT signal_date FROM shadow").fetchone()[0] == "2026-11-30"
    q = b.quote_map
    for bk, n in (("always_short", 10), ("har", 40)):
        want = -round(n * fly_delta(fly600(b), q, 600.0, TODAY))
        assert led.hedge_shares(bk) == want
    assert want != 0
    js = json.loads((tmp / "out" / "runs" / "2026-12-01.json").read_text())
    assert js["status"] == "done" and js["signal"]["weight"] == pytest.approx(1.0)
    assert js["signal"]["date"] == "2026-11-30" and js["account"] == {"equity": 100_000.0, "options_bp": 500_000.0}
    assert js["shadow"]["call_bid_ask"] == [9.9, 10.1] and js["shadow"]["spy"] == 600.0
    assert [(o["id"], o["filled"], o["fill_price"]) for o in js["orders"]] == [
        ("fake-1", 10, pytest.approx(16.0)), ("fake-2", 40, pytest.approx(16.0))]
    assert led.last_run_date() == TODAY
    assert not [k for k in entries(led) if k[1] != "2026-12-01"]  # first run ever: nothing missed


def test_rerun_same_day_is_noop(env):
    b, *_ = env
    go(env)
    n = len(b.submitted)
    assert go(env)["status"] == "already_ran"
    assert len(b.submitted) == n


def test_partial_fill_records_filled_qty(env):
    b, led, *_ = env
    b.fill_next = 3
    go(env)
    t = [t for t in led.open_tranches() if t.book == "always_short"][0]
    assert t.contracts == 3 and t.credit == pytest.approx(16.0)
    assert entries(led)[("always_short", "2026-12-01")] == ("partial", None, 3)


def test_unfilled_entry_logged(env):
    b, led, *_ = env
    b.fill = "none"
    go(env)
    assert led.open_tranches() == []
    assert entries(led)[("always_short", "2026-12-01")][:2] == ("unfilled", "unfilled")
    assert all(o["canceled"] for o in b._orders.values())


def test_late_fill_before_cancel_is_recorded(env):
    b, led, *_ = env
    b.fill_next = "none"
    b.fill_on_poll = (2, "full")
    go(env)
    assert {t.book: t.contracts for t in led.open_tranches()}["always_short"] == 10


def test_bad_quote_skips_with_no_quote(env):
    b, led, *_ = env
    b.quote_map[fly600(b).long_call] = Quote(0.0, 0.1)
    go(env)
    assert b.submitted == []
    assert entries(led)[("always_short", "2026-12-01")][:2] == ("skipped", "no_quote")
    assert entries(led)[("har", "2026-12-01")][:2] == ("skipped", "no_quote")
    assert led._db.execute("SELECT COUNT(*) FROM shadow").fetchone()[0] == 1


def test_no_contract_skips(env):
    b, led, *_ = env
    b.contracts.clear()
    go(env)
    assert entries(led)[("har", "2026-12-01")][:2] == ("skipped", "no_contract")


def test_late_run_places_no_orders(env):
    b, led, *_ = env
    b.clock = b.clock.replace(hour=15, minute=59)
    assert go(env)["status"] == "late"
    assert b.submitted == []
    assert {v[:2] for v in entries(led).values()} == {("skipped", "late")}
    assert len(entries(led)) == 2


def test_too_early_run_records_nothing_and_does_not_block_real_run(env):
    b, led, tmp, _ = env
    b.clock = b.clock.replace(hour=15, minute=34)
    assert go(env)["status"] == "too_early"
    assert entries(led) == {} and led.last_run_date() is None and b.submitted == []
    assert not (tmp / "out" / "runs" / "2026-12-01.json").exists()
    b.clock = b.clock.replace(minute=40)
    assert go(env)["status"] == "done"
    assert entries(led)[("har", "2026-12-01")][0] == "filled"


def test_early_close_day_skips(env):
    b, led, *_ = env
    b.calendar[TODAY] = Session(b.calendar[TODAY].open, b.calendar[TODAY].close.replace(hour=13))
    assert go(env)["status"] == "early_close"
    assert b.submitted == []
    assert {v[:2] for v in entries(led).values()} == {("skipped", "early_close")}


def test_closed_day_returns_closed(env):
    b, led, *_ = env
    del b.calendar[TODAY]
    assert go(env)["status"] == "closed"
    assert led.last_run_date() is None


def test_skip_then_rerun_never_raises(env):
    b, *_ = env
    b.clock = b.clock.replace(hour=15, minute=59)
    go(env)
    go(env)


def test_missed_days_logged(env):
    b, led, *_ = env
    led.start_run(date(2026, 11, 30), "x")
    led.finish_run(date(2026, 11, 30), "done")
    b.clock = datetime(2026, 12, 3, 15, 40, tzinfo=ET)
    go(env, inputs=mk_inputs(date(2026, 12, 2)))
    e = entries(led)
    for d in ("2026-12-01", "2026-12-02"):
        for bk in ("always_short", "har"):
            assert e[(bk, d)][:2] == ("skipped", "missed")
    assert led._db.execute("SELECT signal_date FROM entries WHERE entry_date='2026-12-02' LIMIT 1"
                           ).fetchone()[0] == "2026-12-01"
    assert e[("har", "2026-12-03")][1] == "no_contract"  # only 20 sessions to the 12-31 expiry


def test_stale_input_only_skips_har(env):
    led = env[1]
    go(env, inputs=mk_inputs(date(2026, 11, 27)))
    e = entries(led)
    assert e[("har", "2026-12-01")][:2] == ("skipped", "stale_input")
    assert e[("always_short", "2026-12-01")][0] == "filled"


def test_insufficient_bp_skips(env):
    b, led, *_ = env
    b.set_account(100_000.0, 20_000.0)
    go(env)
    assert b.submitted == []
    assert entries(led)[("always_short", "2026-12-01")][:2] == ("skipped", "insufficient_bp")


def test_zero_contracts(env):
    b, led, *_ = env
    b.fill = "full"
    r = run_day(b, led, HarModel(0.0, (0, 0, 0), 1e9, 0.0), mk_inputs(), env[2] / "out", "r",
                notify=env[3].append)
    assert entries(led)[("har", "2026-12-01")][:2] == ("zero", "zero_contracts")
    assert r["status"] == "done"


def seed_tranche(b, led, book="always_short", n=5, entry=date(2026, 11, 2)):
    fly = fly600(b)
    led.add_tranche(book, date(2026, 10, 30), entry, fly, n, 16.0, 16.0, "old")
    for s, sign in zip(fly.symbols(), (-1, -1, 1, 1)):
        b._pos[s] = b._pos.get(s, 0.0) + sign * n
    return fly


def test_exit_after_21_sessions(env):
    b, led, *_ = env
    fly = seed_tranche(b, led)
    go(env)
    ex = [o for o in b.submitted if o.get("client_order_id", "").startswith("as-2026-12-01-close-")]
    assert len(ex) == 1
    assert ex[0]["client_order_id"] == "as-2026-12-01-close-1"
    assert [(lg.symbol, lg.side) for lg in ex[0]["legs"]] == [
        (fly.short_call, "buy"), (fly.short_put, "buy"), (fly.long_call, "sell"), (fly.long_put, "sell")]
    assert ex[0]["net_credit"] == pytest.approx(-16.0)
    closed = led._db.execute("SELECT status, exit_debit FROM tranches WHERE id=1").fetchone()
    assert (closed[0], closed[1]) == ("closed", pytest.approx(16.0))


def test_no_exit_before_hold(env):
    b, led, *_ = env
    seed_tranche(b, led, entry=date(2026, 11, 3))
    go(env)
    assert not [o for o in b.submitted if "-close-" in o.get("client_order_id", "")]


def test_exit_unfilled_stays_open(env):
    b, led, *_ = env
    seed_tranche(b, led)
    b.fill_next = "none"  # first submitted order is the exit
    go(env)
    assert led._db.execute("SELECT status FROM tranches WHERE id=1").fetchone()[0] == "open"
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='exit_unfilled'").fetchone()[0] == 1


def test_refuses_non_paper_account(env):
    b, led, *_ = env
    b.set_account(1.0, 1.0, is_paper=False)
    with pytest.raises(RuntimeError, match="not a paper account"):
        go(env)
    assert b.submitted == []


def test_reconcile_ignores_unknown_symbols(env):
    b, led, *_ = env
    b._pos["SPY261130C00950000"] = 3.0
    go(env)
    assert not [o for o in b.submitted if o["kind"] == "mleg"
                and any(lg.symbol == "SPY261130C00950000" for lg in o["legs"])]
    ev = led._db.execute("SELECT detail_json FROM events WHERE kind='reconcile_mismatch'").fetchone()
    assert "SPY261130C00950000" in ev[0]


def test_assignment_flags_tranche_and_rebalances_stock(env):
    b, led, _, notes = env
    fly = seed_tranche(b, led, entry=date(2026, 11, 20))
    led.add_hedge(date(2026, 11, 20), "always_short", 50, 600.0, None)
    b._pos[fly.short_call] = 0.0
    del b._pos[fly.short_call]
    b._pos["SPY"] = -500.0
    go(env)
    assert led._db.execute("SELECT status FROM tranches WHERE id=1").fetchone()[0] == "assigned"
    ev = led._db.execute("SELECT detail_json FROM events WHERE kind='assignment'").fetchone()
    assert json.loads(ev[0])["spy_trade"] == 550
    st = [o for o in b.submitted if o["kind"] == "stock"]
    assert st[0]["qty"] == 550 and st[0]["client_order_id"] == "fwd-2026-12-01-assign"
    assert any("assignment" in n for n in notes)
    assert led.expected_positions()["SPY"] == b.positions().get("SPY", 0.0)
    # remaining legs closed in the same run; account and ledger agree on options too
    cl = [o for o in b.submitted if "-assign-close-" in o.get("client_order_id", "")]
    assert len(cl) == 1 and cl[0]["net_credit"] is None and cl[0]["qty"] == 5
    assert [(lg.symbol, lg.side) for lg in cl[0]["legs"]] == [
        (fly.short_put, "buy"), (fly.long_call, "sell"), (fly.long_put, "sell")]
    row = led._db.execute("SELECT status, exit_date, exit_order_id FROM tranches WHERE id=1").fetchone()
    assert row[0] == "assigned" and row[1] == "2026-12-01"
    assert {k: v for k, v in led.expected_positions().items() if v} == {k: v for k, v in b.positions().items() if v}


def test_dry_run_and_error_rows_do_not_hide_missed_days(env):
    b, led, *_ = env
    led.start_run(date(2026, 11, 30), "x")
    led.finish_run(date(2026, 11, 30), "dry_run")
    b.clock = datetime(2026, 12, 3, 15, 40, tzinfo=ET)
    go(env, inputs=mk_inputs(date(2026, 12, 2)))
    assert not [k for k in entries(led) if k[1] < "2026-12-03"]  # no done run ever: nothing missed
    led2 = Ledger(env[2] / "led2.db")
    led2.start_run(date(2026, 11, 27), "x")
    led2.finish_run(date(2026, 11, 27), "done")
    led2.start_run(date(2026, 11, 30), "x")
    led2.finish_run(date(2026, 11, 30), "error")
    run_day(b, led2, MODEL, mk_inputs(date(2026, 12, 2)), env[2] / "out2", "r", notify=env[3].append)
    assert entries(led2)[("har", "2026-11-30")][:2] == ("skipped", "missed")
    led2.close()


def test_dry_run_places_nothing(env):
    b, led, tmp, _ = env
    seed_tranche(b, led)
    s = go(env, dry_run=True)
    assert s["status"] == "dry_run" and b.submitted == []
    assert [o["kind"] for o in s["orders"]].count("entry") == 2
    assert entries(led) == {}
    assert led._db.execute("SELECT COUNT(*) FROM shadow").fetchone()[0] == 0
    assert led._db.execute("SELECT status FROM runs").fetchone()[0] == "dry_run"
    assert go(env)["status"] == "done"  # a dry run never blocks the real run


def test_error_notifies_and_marks_run(env):
    b, led, _, notes = env

    def boom():
        raise RuntimeError("spy down")
    b.spy_price = boom
    with pytest.raises(RuntimeError, match="spy down"):
        go(env)
    assert notes and "spy down" in notes[0]
    assert led._db.execute("SELECT status FROM runs").fetchone()[0] == "error"
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='error'").fetchone()[0] == 1
    js = json.loads((env[2] / "out" / "runs" / "2026-12-01.json").read_text())
    assert js["status"] == "error" and "spy down" in js["error"]


def test_duplicate_order_is_adopted_and_booked(env):
    b, led, _, notes = env
    fly = fly600(b)
    b.submit_mleg(fly.legs(True), 10, 16.0, "as-2026-12-01-open")  # left over from a crashed run, filled
    go(env)
    assert sorted(t.book for t in led.open_tranches()) == ["always_short", "har"]
    as_t = [t for t in led.open_tranches() if t.book == "always_short"][0]
    assert as_t.contracts == 10 and as_t.entry_order_id == "fake-1" and as_t.credit == pytest.approx(16.0)
    assert entries(led)[("always_short", "2026-12-01")][0] == "filled"
    ev = led._db.execute("SELECT detail_json FROM events WHERE kind='duplicate_order'").fetchall()
    assert len(ev) == 1 and json.loads(ev[0][0])["adopted"] is True
    assert any("duplicate" in n for n in notes)
    assert len([o for o in b.submitted if o["client_order_id"] == "as-2026-12-01-open"]) == 1


def test_duplicate_order_already_booked_is_not_double_counted(env):
    b, led, *_ = env
    fly = seed_tranche(b, led, n=10)
    b.fill_next = 6  # a crashed run sent the exit, it part-filled, and the fill was booked
    b.submit_mleg(fly.legs(False), 10, -16.0, "as-2026-12-01-close-1")
    led.add_exit_closed(1, 6, 16.0, "fake-1")
    go(env)
    assert led._db.execute("SELECT exit_closed_qty FROM tranches WHERE id=1").fetchone()[0] == 6
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='already_booked'").fetchone()[0] == 1


def test_one_order_error_does_not_abort_the_batch(env):
    b, led, _, notes = env
    orig = b.submit_mleg

    def flaky(legs, qty, nc, cid):
        if cid.startswith("as-"):
            raise RuntimeError("insufficient options buying power")
        return orig(legs, qty, nc, cid)
    b.submit_mleg = flaky
    s = go(env)
    assert s["status"] == "done"
    assert [t.book for t in led.open_tranches()] == ["har"]
    assert ("always_short", "2026-12-01") not in entries(led) and entries(led)[("har", "2026-12-01")][0] == "filled"
    assert s["books"]["always_short"] == "no_order"
    ev = led._db.execute("SELECT detail_json FROM events WHERE kind='order_error'").fetchall()
    assert len(ev) == 1 and "as-2026-12-01-open" in ev[0][0]
    assert any("as-2026-12-01-open" in n for n in notes)
    assert led.hedge_shares("har") != 0  # hedging still ran


def test_exit_error_does_not_block_entries(env):
    b, led, *_ = env
    seed_tranche(b, led)
    orig = b.submit_mleg

    def flaky(legs, qty, nc, cid):
        if "-close-" in cid:
            raise RuntimeError("500")
        return orig(legs, qty, nc, cid)
    b.submit_mleg = flaky
    assert go(env)["status"] == "done"
    assert led._db.execute("SELECT status FROM tranches WHERE id=1").fetchone()[0] == "open"
    assert {t.book for t in led.open_tranches() if t.id > 1} == {"always_short", "har"}


def test_settle_error_on_one_order_does_not_stop_the_other(env):
    b, led, _, notes = env
    orig = b.order

    def flaky(oid):
        if oid == "fake-1":
            raise RuntimeError("timeout")
        return orig(oid)
    b.order = flaky
    s = go(env)
    assert s["status"] == "done"
    assert [t.book for t in led.open_tranches()] == ["har"]
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='order_error'").fetchone()[0] >= 1


def test_partial_exit_retries_only_the_remainder(env):
    b, led, *_ = env
    fly = seed_tranche(b, led, n=10)
    b.fill_next = 6  # first order of day 1 is the exit; fill price is the mid (16.0)
    go(env)
    row = led._db.execute("SELECT status, exit_closed_qty FROM tranches WHERE id=1").fetchone()
    assert (row[0], row[1]) == ("open", 6)
    assert led.expected_positions()[fly.long_call] == 4 + 50  # remainder + day-1 entries (10 + 40)
    nz = lambda d: {k: v for k, v in d.items() if v}  # noqa: E731
    assert nz(led.expected_positions()) == nz(b.positions())
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='exit_partial'").fetchone()[0] == 1
    b.clock = datetime(2026, 12, 2, 15, 40, tzinfo=ET)
    orig = b.submit_mleg
    b.submit_mleg = lambda legs, qty, nc, cid: orig(legs, qty, -7.0 if "-close-" in cid else nc, cid)
    go(env, inputs=mk_inputs(date(2026, 12, 1)))
    cl = [o for o in b.submitted if o.get("client_order_id") == "as-2026-12-02-close-1"]
    assert len(cl) == 1 and cl[0]["qty"] == 4  # never the original 10
    row = led._db.execute("SELECT status, exit_date, exit_debit FROM tranches WHERE id=1").fetchone()
    assert (row[0], row[1]) == ("closed", "2026-12-02")
    assert row[2] == pytest.approx((6 * 16.0 + 4 * 7.0) / 10)
    assert nz(led.expected_positions()) == nz(b.positions())  # no reversed position left behind


def test_partial_exit_does_not_look_like_assignment(env):
    b, led, *_ = env
    seed_tranche(b, led, n=10)
    b.fill_next = 6
    go(env)
    b.clock = datetime(2026, 12, 2, 15, 40, tzinfo=ET)
    go(env, inputs=mk_inputs(date(2026, 12, 1)))
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind IN ('assignment','reconcile_mismatch')"
                           ).fetchone()[0] == 0


def expired_fly(b, expiry):
    return replace(fly600(b), expiry=expiry)


def test_tranches_at_or_past_expiry_are_never_traded(env):
    b, led, _, notes = env
    for exp, entry in ((date(2026, 11, 30), date(2026, 10, 30)), (TODAY, date(2026, 11, 2))):
        led.add_tranche("always_short", date(2026, 10, 29), entry, expired_fly(b, exp), 5, 16.0, 16.0, "old")
    led.add_tranche("har", date(2026, 10, 29), date(2026, 11, 2), expired_fly(b, date(2026, 12, 1)), 3, 16.0, 16.0, "old")
    led.assign_tranche(3, ["x"])  # assigned-pending past expiry too
    s = go(env)
    assert s["status"] == "done"
    st = {r[0]: r[1] for r in led._db.execute("SELECT id, status FROM tranches WHERE id<=3")}
    assert st == {1: "expired", 2: "expired", 3: "expired"}
    sent = [o["client_order_id"] for o in b.submitted if o["kind"] == "mleg"]
    assert sent == ["as-2026-12-01-open", "har-2026-12-01-open"]  # no close and no assign-close orders
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='expired_open'").fetchone()[0] == 3
    assert len([n for n in notes if "expiry" in n]) == 3
    assert {t.id for t in led.open_tranches()} == {4, 5} and led.pending_assigned() == []
    assert not [k for k in led.expected_positions() if k.startswith("SPY2612") and k.endswith("00540000")]
    assert entries(led)[("har", "2026-12-01")][0] == "filled"  # the run kept going, books still entered


def test_expired_tranche_in_dry_run_is_excluded_without_writes(env):
    b, led, *_ = env
    led.add_tranche("always_short", date(2026, 10, 29), date(2026, 11, 2), expired_fly(b, TODAY), 5, 16.0, 16.0, "old")
    s = go(env, dry_run=True)
    assert s["status"] == "dry_run" and b.submitted == []
    assert [e["kind"] for e in s["events"]].count("expired_open") == 1
    assert led._db.execute("SELECT status FROM tranches WHERE id=1").fetchone()[0] == "open"  # nothing written
    assert [o["kind"] for o in s["orders"]].count("exit") == 0


def test_hedge_uses_remaining_contracts_after_partial_exit(env):
    b, led, *_ = env
    seed_tranche(b, led, n=10, entry=date(2026, 11, 20))  # not due for exit
    led.add_exit_closed(1, 6, 16.0, "x")  # 4 still held, plus today's 10 contracts
    go(env)
    d = fly_delta(fly600(b), b.quote_map, 600.0, TODAY)
    assert led.hedge_shares("always_short") == -round(14 * d) != -round(20 * d)


def test_hedge_skipped_on_bad_quote_keeps_shares(env):
    b, led, *_ = env
    seed_tranche(b, led, entry=date(2026, 11, 20))
    led.add_hedge(date(2026, 11, 20), "always_short", 7, 600.0, None)
    b.quote_map[fly600(b).short_call] = Quote(0.0, 0.0)
    go(env)
    assert led.hedge_shares("always_short") == 7
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='hedge_skipped'").fetchone()[0] >= 1


def test_spy_only_mismatch_reports_and_run_continues(env):
    b, led, _, notes = env
    seed_tranche(b, led)  # due for exit
    led.add_hedge(date(2026, 11, 2), "always_short", -100, 600.0, None)
    b._pos["SPY"] = -70.0
    s = go(env)
    assert s["status"] == "done"
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='assignment'").fetchone()[0] == 0
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='reconcile_mismatch'").fetchone()[0] == 1
    assert any("reconcile" in n for n in notes)
    assert led._db.execute("SELECT status FROM tranches WHERE id=1").fetchone()[0] == "closed"


def slow_stock(b, fill_on_poll=None):
    orig = b.submit_stock

    def wrapped(qty, cid):
        b.fill_next, b.fill_on_poll = "none", fill_on_poll
        return orig(qty, cid)
    b.submit_stock = wrapped


def test_hedge_fill_landing_after_submit_is_recorded(env):
    b, led, *_ = env
    slow_stock(b, (3, "full"))
    go(env)
    want = -round(10 * fly_delta(fly600(b), b.quote_map, 600.0, TODAY))
    assert want != 0 and led.hedge_shares("always_short") == want
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='hedge_pending'").fetchone()[0] == 0


def test_hedge_never_filled_is_not_booked(env):
    b, led, *_ = env
    slow_stock(b)
    go(env)
    assert led.hedge_shares("always_short") == 0 and led.hedge_shares("har") == 0
    assert led._db.execute("SELECT COUNT(*) FROM events WHERE kind='hedge_pending'").fetchone()[0] == 2


def test_fill_landing_while_cancel_pending_is_recorded(env):
    b, led, *_ = env
    b.cancel = lambda oid: None  # cancel acknowledged only later
    b.fill_next = "none"
    b.fill_on_poll = (22, "full")
    go(env)
    assert {t.book: t.contracts for t in led.open_tranches()}["always_short"] == 10
    assert entries(led)[("always_short", "2026-12-01")][0] == "filled"


def test_orders_after_cutoff_are_skipped_as_late(env):
    b, led, *_ = env
    seed_tranche(b, led)  # exit due
    inputs = mk_inputs()

    def slow():
        b.clock = b.clock.replace(hour=15, minute=58, second=30)
        return inputs()
    go(env, inputs=slow)
    assert b.submitted == []
    assert entries(led)[("always_short", "2026-12-01")][:2] == ("skipped", "late")
    kinds = [r[0] for r in led._db.execute("SELECT kind FROM events")]
    assert kinds.count("late_skip") >= 2  # the exit and the hedge


def test_last_session_before_expiry_exits_at_market(env):
    b, led, *_ = env
    b.clock = datetime(2026, 12, 30, 15, 40, tzinfo=ET)
    seed_tranche(b, led, entry=date(2026, 11, 30))
    go(env, inputs=mk_inputs(date(2026, 12, 29)))
    ex = [o for o in b.submitted if "-close-" in o.get("client_order_id", "")]
    assert len(ex) == 1 and ex[0]["net_credit"] is None


def test_assigned_legs_stay_expected_until_closed_then_retry(env):
    b, led, *_ = env
    fly = seed_tranche(b, led, entry=date(2026, 11, 20))
    del b._pos[fly.short_call]
    b._pos["SPY"] = -500.0
    orig = b.submit_mleg

    def no_fill(legs, qty, nc, cid):  # option orders never fill; stock orders do
        b.fill_next = "none"
        return orig(legs, qty, nc, cid)
    b.submit_mleg = no_fill
    go(env)
    b.submit_mleg = orig
    exp = led.expected_positions()
    assert led._db.execute("SELECT exit_date FROM tranches WHERE id=1").fetchone()[0] is None
    assert exp[fly.long_call] == 5 and fly.short_call not in exp  # remaining legs still expected
    b.clock = datetime(2026, 12, 2, 15, 40, tzinfo=ET)
    go(env, inputs=mk_inputs(date(2026, 12, 1)))
    assert led._db.execute("SELECT exit_date FROM tranches WHERE id=1").fetchone()[0] == "2026-12-02"
    nz = lambda d: {k: v for k, v in d.items() if v}  # noqa: E731
    assert nz(led.expected_positions()) == nz(b.positions())  # day-2 entries overlap; totals must match


def test_partial_assign_close_retries_only_the_remainder(env):
    b, led, *_ = env
    fly = seed_tranche(b, led, entry=date(2026, 11, 20))
    del b._pos[fly.short_call]
    b._pos["SPY"] = -500.0
    orig = b.submit_mleg

    def part(legs, qty, nc, cid):  # the fake reports net_credit as the fill price
        if "assign-close" in cid:
            b.fill_next, nc = 3, 4.0
        return orig(legs, qty, nc, cid)
    b.submit_mleg = part
    go(env)
    b.submit_mleg = orig
    assert led._db.execute("SELECT exit_date, assigned_closed_qty FROM tranches WHERE id=1").fetchone()[:] == (None, 3)
    assert led.expected_positions()[fly.long_call] == 2 + 50  # 2 left of the seeded tranche + day-1 entries
    b.clock = datetime(2026, 12, 2, 15, 40, tzinfo=ET)
    b.submit_mleg = lambda legs, qty, nc, cid: orig(legs, qty, 7.0 if "assign-close" in cid else nc, cid)
    go(env, inputs=mk_inputs(date(2026, 12, 1)))
    cl = [o for o in b.submitted if o.get("client_order_id") == "as-2026-12-02-assign-close-1"]
    assert len(cl) == 1 and cl[0]["qty"] == 2
    assert led._db.execute("SELECT exit_date FROM tranches WHERE id=1").fetchone()[0] == "2026-12-02"
    assert led._db.execute("SELECT exit_debit FROM tranches WHERE id=1").fetchone()[0] == pytest.approx(
        (3 * 4.0 + 2 * 7.0) / 5)
    nz = lambda d: {k: v for k, v in d.items() if v}  # noqa: E731
    assert nz(led.expected_positions()) == nz(b.positions())
    s = json.loads((env[2] / "out" / "runs" / "2026-12-02.json").read_text())
    assert s["account"]["equity"] == 100_000.0


def test_account_block_present_on_no_quote_day(env):
    b, led, tmp, _ = env
    b.quote_map[fly600(b).long_call] = Quote(0.0, 0.1)
    go(env)
    assert json.loads((tmp / "out" / "runs" / "2026-12-01.json").read_text())["account"]["options_bp"] == 500_000.0
