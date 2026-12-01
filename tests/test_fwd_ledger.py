import sqlite3
from datetime import date

import pandas as pd
import pytest

from volj.fwd.contracts import Fly
from volj.fwd.ledger import Ledger

d0, d1, d2 = date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 9)
FLY = Fly(date(2026, 12, 31), 680.0, 690.0, 670.0, "C680", "P680", "C690", "P670")


@pytest.fixture
def L(tmp_path):
    return Ledger(tmp_path / "l.sqlite")


def test_entry_unique_per_book_and_day(L):
    L.record_entry("har", d1, d0, 0.3, 12, "filled")
    assert L.entry_exists("har", d1) and not L.entry_exists("always_short", d1)
    with pytest.raises(sqlite3.IntegrityError):
        L.record_entry("har", d1, d0, 0.3, 12, "filled")


def test_record_entry_if_absent(L):
    assert L.record_entry_if_absent("har", d1, d0, 0.0, 0, "skipped", "late") is True
    assert L.record_entry_if_absent("har", d1, d0, 0.0, 0, "skipped", "late") is False
    assert L.record_entry_if_absent("always_short", d1, d0, 1.0, 5, "filled") is True


def test_record_entry_validates(L):
    with pytest.raises(ValueError):
        L.record_entry("har", d1, d0, 0.3, 1, "bogus")
    with pytest.raises(ValueError):
        L.record_entry("har", d1, d0, 0.3, 1, "skipped", "nonsense")


def test_tranche_lifecycle_and_expected_positions(L):
    tid = L.add_tranche("always_short", d0, d1, FLY, 10, 16.5, 16.6, "o1")
    assert L.expected_positions() == {"C680": -10, "P680": -10, "C690": 10, "P670": 10, "SPY": 0}
    t = L.open_tranches("always_short")[0]
    assert t.fly == FLY and t.id == tid and t.entry_date == d1 and t.expiry == FLY.expiry
    assert t.credit == 16.5 and t.exit_date is None and t.status == "open"
    assert L.open_tranches("har") == []
    L.close_tranche(tid, d2, 5.0, "o2")
    assert L.open_tranches() == []
    assert L.expected_positions() == {"SPY": 0}


def test_flag_tranche_removes_from_open(L):
    tid = L.add_tranche("har", d0, d1, FLY, 3, 10.0, 10.1, "o1")
    L.flag_tranche(tid, "assigned")
    assert L.open_tranches() == []
    with pytest.raises(ValueError):
        L.flag_tranche(tid, "weird")


def test_expected_positions_sums_books_and_hedges(L):
    L.add_tranche("har", d0, d1, FLY, 3, 10.0, 10.1, "o1")
    L.add_tranche("always_short", d0, d1, FLY, 2, 10.0, 10.1, "o2")
    L.add_hedge(d1, "har", 30, 680.0, "h1")
    L.add_hedge(d1, "always_short", -12, 680.0, "h2")
    exp = L.expected_positions()
    assert exp["C680"] == -5 and exp["C690"] == 5 and exp["SPY"] == 18


def test_hedge_shares_per_book(L):
    L.add_hedge(d1, "har", 30, 680.0, "h1")
    L.add_hedge(d2, "har", -12, 681.0, "h2")
    L.add_hedge(d1, "always_short", 7, 680.0, "h3")
    assert L.hedge_shares("har") == 18 and L.hedge_shares("always_short") == 7
    assert L.hedge_shares("nobody") == 0


def test_start_run_idempotent(L):
    assert L.last_run_date() is None
    assert L.start_run(d1, "abc") is True
    L.finish_run(d1, "done")
    assert L.start_run(d1, "abc") is False
    assert L.last_run_date() == d1


@pytest.mark.parametrize("status", ["dry_run", "error", "started"])
def test_non_done_run_does_not_block(L, status):
    assert L.start_run(d1, "abc") is True
    L.finish_run(d1, status)
    assert L.start_run(d1, "def") is True


def test_shadow_and_events(L):
    L.add_shadow(d1, d0, "C680", "P680", 680.0, date(2026, 12, 31), 5.0, 5.2, 4.8, 5.0, 680.3)
    row = L._db.execute("SELECT * FROM shadow").fetchone()
    assert row["signal_date"] == "2026-12-01" and row["spy"] == 680.3
    L.add_event(d1, "note", {"a": 1})
    assert L._db.execute("SELECT detail_json FROM events").fetchone()[0] == '{"a": 1}'


def test_ledger_persists_across_reopen(tmp_path):
    p = tmp_path / "sub" / "l.sqlite"
    a = Ledger(p)
    a.record_entry("har", d1, d0, 0.3, 12, "filled")
    a.add_tranche("har", d0, d1, FLY, 12, 16.5, 16.6, "o1")
    a.add_hedge(d1, "har", 5, 680.0, "h")
    a.close()
    b = Ledger(p)
    assert b.entry_exists("har", d1)
    assert b.open_tranches()[0].fly == FLY
    assert b.hedge_shares("har") == 5


def test_last_run_date_counts_only_done(tmp_path):
    led = Ledger(tmp_path / "l.db")
    assert led.last_run_date() is None
    for d, st in ((date(2026, 11, 2), "done"), (date(2026, 11, 3), "dry_run"), (date(2026, 11, 4), "error")):
        led.start_run(d, "x")
        led.finish_run(d, st)
    assert led.last_run_date() == date(2026, 11, 2)


def test_read_accessors(L):
    L.record_entry("har", d1, d0, 0.3, 12, "filled")
    L.record_entry("always_short", d1, d0, 1.0, 0, "skipped", "late")
    tid = L.add_tranche("har", d0, d1, FLY, 12, 16.5, 16.4, "o1")
    L.add_hedge(d1, "har", 50, 600.0, "h1")
    L.add_hedge(d2, "always_short", -5, 601.0, None)
    L.add_shadow(d1, d0, "C", "P", 600.0, d2, 1, 1.1, 1, 1.1, 600.0)
    L.add_event(d1, "exit_partial", {"x": 1})
    L.start_run(d1, "rev"); L.finish_run(d1, "done")
    assert [t.id for t in L.all_tranches()] == [tid] and L.all_tranches("always_short") == []
    e = L.entries()
    assert len(e) == 2 and e["entry_date"].iloc[0] == pd.Timestamp(d1) and len(L.entries("har")) == 1
    assert list(L.hedges("har")["shares"]) == [50] and len(L.hedges()) == 2
    s = L.shadow_rows()
    assert s["signal_date"].iloc[0] == pd.Timestamp(d0) and s["strike"].iloc[0] == 600.0
    assert list(L.runs()["status"]) == ["done"]
    assert L.events("exit_partial") == [{"date": d1, "kind": "exit_partial", "detail": {"x": 1}}]
    assert L.events("nope") == []


def test_partial_exits_accumulate_and_finish_with_weighted_debit(L):
    tid = L.add_tranche("har", d0, d1, FLY, 10, 16.5, 16.6, "o1")
    L.add_exit_closed(tid, 6, 16.0, "x1")
    t = L.open_tranches()[0]
    assert (t.exit_closed, t.remaining, t.exit_order_id) == (6, 4, "x1")
    assert L.expected_positions()["C680"] == -4
    L.add_exit_closed(tid, 4, 7.0, "x2")
    L.finish_exit(tid, d2, "x2")
    row = L._db.execute("SELECT status, exit_date, exit_debit FROM tranches").fetchone()
    assert (row[0], row[1]) == ("closed", d2.isoformat()) and row[2] == pytest.approx(12.4)
    assert L.expected_positions() == {"SPY": 0}


def test_unknown_partial_exit_price_makes_debit_unknown(L):
    tid = L.add_tranche("har", d0, d1, FLY, 4, 16.5, 16.6, "o1")
    L.add_exit_closed(tid, 1, 5.0, "x1")
    L.add_exit_closed(tid, 3, None, "x2")
    L.finish_exit(tid, d2, "x2")
    assert L._db.execute("SELECT exit_debit FROM tranches").fetchone()[0] is None


def test_expire_tranche_excludes_everywhere(L):
    a = L.add_tranche("har", d0, d1, FLY, 3, 10.0, 10.1, "o1")
    b = L.add_tranche("har", d0, d1, FLY, 2, 10.0, 10.1, "o2")
    L.assign_tranche(b, ["C680"])
    L.expire_tranche(a)
    L.expire_tranche(b)
    assert L.open_tranches() == [] and L.pending_assigned() == []
    assert L.expected_positions() == {"SPY": 0}
    with pytest.raises(KeyError):
        L.expire_tranche(a)  # no longer open or assigned
    assert [t.status for t in L.all_tranches()] == ["expired", "expired"]


def test_expected_positions_exclude(L):
    a = L.add_tranche("har", d0, d1, FLY, 3, 10.0, 10.1, "o1")
    assert L.expected_positions({a}) == {"SPY": 0}


def test_booked_order_lookups(L):
    L.add_tranche("har", d0, d1, FLY, 3, 10.0, 10.1, "o1")
    L.add_hedge(d1, "har", 5, 600.0, "h1")
    assert L.entry_order_booked("o1") and not L.entry_order_booked("o2")
    assert L.hedge_booked("h1") and not L.hedge_booked("h2")
