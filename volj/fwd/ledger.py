"""SQLite ledger: per-book source of truth (the Alpaca account nets both books' positions)."""

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from volj.config_fwd import SKIP_REASONS
from volj.fwd.contracts import Fly

ENTRY_STATUSES = ("filled", "partial", "unfilled", "skipped", "zero")
TRANCHE_STATUSES = ("open", "closed", "assigned", "expired")

_DDL = """
CREATE TABLE IF NOT EXISTS entries(
    book TEXT NOT NULL, entry_date TEXT NOT NULL, signal_date TEXT NOT NULL,
    weight REAL NOT NULL, contracts INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT,
    UNIQUE(book, entry_date));
CREATE TABLE IF NOT EXISTS tranches(
    id INTEGER PRIMARY KEY AUTOINCREMENT, book TEXT NOT NULL, signal_date TEXT NOT NULL,
    entry_date TEXT NOT NULL, expiry TEXT NOT NULL, k_center REAL NOT NULL,
    k_call_wing REAL NOT NULL, k_put_wing REAL NOT NULL, legs_json TEXT NOT NULL,
    contracts INTEGER NOT NULL, credit REAL NOT NULL, mid_at_submit REAL NOT NULL,
    entry_order_id TEXT, exit_date TEXT, exit_debit REAL, exit_order_id TEXT,
    status TEXT NOT NULL DEFAULT 'open', assigned_legs TEXT, assigned_closed_qty INTEGER NOT NULL DEFAULT 0,
    assigned_debit_sum REAL DEFAULT 0, exit_closed_qty INTEGER NOT NULL DEFAULT 0,
    exit_debit_sum REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS hedges(
    date TEXT NOT NULL, book TEXT NOT NULL, shares INTEGER NOT NULL, price REAL NOT NULL,
    order_id TEXT);
CREATE TABLE IF NOT EXISTS shadow(
    entry_date TEXT PRIMARY KEY, signal_date TEXT, call_symbol TEXT, put_symbol TEXT,
    strike REAL, expiry TEXT, call_bid REAL, call_ask REAL, put_bid REAL, put_ask REAL, spy REAL);
CREATE TABLE IF NOT EXISTS events(date TEXT NOT NULL, kind TEXT NOT NULL, detail_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs(
    date TEXT PRIMARY KEY, started_at TEXT NOT NULL, git_rev TEXT, status TEXT NOT NULL);
"""


def _iso(d: date) -> str:
    return d.isoformat()


def _d(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def _fly_to_json(fly: Fly) -> str:
    return json.dumps({
        "expiry": _iso(fly.expiry), "k_center": fly.k_center, "k_call_wing": fly.k_call_wing,
        "k_put_wing": fly.k_put_wing, "short_call": fly.short_call, "short_put": fly.short_put,
        "long_call": fly.long_call, "long_put": fly.long_put})


def _fly_from_json(s: str) -> Fly:
    j = json.loads(s)
    j["expiry"] = date.fromisoformat(j["expiry"])
    return Fly(**j)


@dataclass(frozen=True)
class Tranche:
    id: int
    book: str
    signal_date: date
    entry_date: date
    expiry: date
    k_center: float
    k_call_wing: float
    k_put_wing: float
    fly: Fly
    contracts: int
    credit: float
    mid_at_submit: float
    entry_order_id: str | None
    exit_date: date | None
    exit_debit: float | None
    exit_order_id: str | None
    status: str
    assigned_legs: tuple[str, ...] = ()  # short legs assigned away (status 'assigned')
    assigned_closed: int = 0  # contracts of the surviving legs already closed
    exit_closed: int = 0  # contracts of an open tranche already bought back by partial exit fills

    @property
    def remaining(self) -> int:
        """Contracts still held on the account."""
        return self.contracts - (self.assigned_closed if self.status == "assigned" else self.exit_closed)


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_DDL)
        if "assigned_legs" not in {r[1] for r in self._db.execute("PRAGMA table_info(tranches)")}:
            self._db.execute("ALTER TABLE tranches ADD COLUMN assigned_legs TEXT")
        if "assigned_closed_qty" not in {r[1] for r in self._db.execute("PRAGMA table_info(tranches)")}:
            self._db.execute("ALTER TABLE tranches ADD COLUMN assigned_closed_qty INTEGER NOT NULL DEFAULT 0")
        if "assigned_debit_sum" not in {r[1] for r in self._db.execute("PRAGMA table_info(tranches)")}:
            self._db.execute("ALTER TABLE tranches ADD COLUMN assigned_debit_sum REAL DEFAULT 0")
        if "exit_closed_qty" not in {r[1] for r in self._db.execute("PRAGMA table_info(tranches)")}:
            self._db.execute("ALTER TABLE tranches ADD COLUMN exit_closed_qty INTEGER NOT NULL DEFAULT 0")
        if "exit_debit_sum" not in {r[1] for r in self._db.execute("PRAGMA table_info(tranches)")}:
            self._db.execute("ALTER TABLE tranches ADD COLUMN exit_debit_sum REAL DEFAULT 0")
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def _write(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        try:
            cur = self._db.execute(sql, args)
            self._db.commit()
        except Exception:
            self._db.rollback()
            raise
        return cur

    # entries
    def record_entry(self, book: str, entry_date: date, signal_date: date, weight: float,
                     contracts: int, status: str, reason: str | None = None) -> None:
        if status not in ENTRY_STATUSES:
            raise ValueError(f"bad entry status {status!r}")
        if reason is not None and reason not in SKIP_REASONS:
            raise ValueError(f"bad skip reason {reason!r}")
        self._write("INSERT INTO entries(book, entry_date, signal_date, weight, contracts, status, reason)"
                    " VALUES(?,?,?,?,?,?,?)",
                    (book, _iso(entry_date), _iso(signal_date), weight, contracts, status, reason))

    def record_entry_if_absent(self, book: str, entry_date: date, signal_date: date, weight: float,
                               contracts: int, status: str, reason: str | None = None) -> bool:
        if self.entry_exists(book, entry_date):
            return False
        try:
            self.record_entry(book, entry_date, signal_date, weight, contracts, status, reason)
        except sqlite3.IntegrityError:
            return False
        return True

    def entry_exists(self, book: str, entry_date: date) -> bool:
        return self._db.execute("SELECT 1 FROM entries WHERE book=? AND entry_date=?",
                                (book, _iso(entry_date))).fetchone() is not None

    # tranches
    def add_tranche(self, book: str, signal_date: date, entry_date: date, fly: Fly, contracts: int,
                    credit: float, mid_at_submit: float, order_id: str) -> int:
        cur = self._write(
            "INSERT INTO tranches(book, signal_date, entry_date, expiry, k_center, k_call_wing,"
            " k_put_wing, legs_json, contracts, credit, mid_at_submit, entry_order_id, status)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?, 'open')",
            (book, _iso(signal_date), _iso(entry_date), _iso(fly.expiry), fly.k_center,
             fly.k_call_wing, fly.k_put_wing, _fly_to_json(fly), contracts, credit,
             mid_at_submit, order_id))
        return int(cur.lastrowid)

    @staticmethod
    def _tranche(r: sqlite3.Row) -> Tranche:
        return Tranche(
            id=r["id"], book=r["book"], signal_date=_d(r["signal_date"]), entry_date=_d(r["entry_date"]),
            expiry=_d(r["expiry"]), k_center=r["k_center"], k_call_wing=r["k_call_wing"],
            k_put_wing=r["k_put_wing"], fly=_fly_from_json(r["legs_json"]), contracts=r["contracts"],
            credit=r["credit"], mid_at_submit=r["mid_at_submit"], entry_order_id=r["entry_order_id"],
            exit_date=_d(r["exit_date"]), exit_debit=r["exit_debit"], exit_order_id=r["exit_order_id"],
            status=r["status"], assigned_legs=tuple(json.loads(r["assigned_legs"] or "[]")),
            assigned_closed=r["assigned_closed_qty"] or 0, exit_closed=r["exit_closed_qty"] or 0)

    def open_tranches(self, book: str | None = None) -> list[Tranche]:
        sql, args = "SELECT * FROM tranches WHERE status='open'", ()
        if book is not None:
            sql, args = sql + " AND book=?", (book,)
        rows = self._db.execute(sql + " ORDER BY id", args).fetchall()
        return [self._tranche(r) for r in rows]

    def close_tranche(self, tranche_id: int, exit_date: date, debit: float, order_id: str) -> None:
        cur = self._write("UPDATE tranches SET status='closed', exit_date=?, exit_debit=?, exit_order_id=?"
                          " WHERE id=?", (_iso(exit_date), debit, order_id, tranche_id))
        if cur.rowcount != 1:
            raise KeyError(f"no tranche {tranche_id}")

    def add_exit_closed(self, tranche_id: int, qty: int, price: float | None, order_id: str) -> None:
        """Accumulate a partial exit fill; an unknown fill price makes the debit sum NULL (unknown).
        order_id marks the last order booked, so a rerun can tell it was already counted."""
        cur = self._write("UPDATE tranches SET exit_closed_qty=exit_closed_qty+?,"
                          " exit_debit_sum=exit_debit_sum+?, exit_order_id=? WHERE id=? AND status='open'",
                          (qty, None if price is None else qty * price, order_id, tranche_id))
        if cur.rowcount != 1:
            raise KeyError(f"no open tranche {tranche_id}")

    def finish_exit(self, tranche_id: int, exit_date: date, order_id: str) -> None:
        """Close a tranche whose partial exits sum to its contracts; debit is the qty-weighted average."""
        cur = self._write("UPDATE tranches SET status='closed', exit_date=?, exit_debit=exit_debit_sum/contracts,"
                          " exit_order_id=? WHERE id=? AND status='open'",
                          (_iso(exit_date), order_id, tranche_id))
        if cur.rowcount != 1:
            raise KeyError(f"no open tranche {tranche_id}")

    def expire_tranche(self, tranche_id: int) -> None:
        """The tranche reached its expiry day unclosed: never traded again, excluded from expected positions."""
        cur = self._write("UPDATE tranches SET status='expired' WHERE id=? AND status IN ('open','assigned')",
                          (tranche_id,))
        if cur.rowcount != 1:
            raise KeyError(f"no open or assigned tranche {tranche_id}")

    def flag_tranche(self, tranche_id: int, status: str) -> None:
        if status not in TRANCHE_STATUSES:
            raise ValueError(f"bad tranche status {status!r}")
        cur = self._write("UPDATE tranches SET status=? WHERE id=?", (status, tranche_id))
        if cur.rowcount != 1:
            raise KeyError(f"no tranche {tranche_id}")

    def assign_tranche(self, tranche_id: int, gone: list[str]) -> None:
        """Flag assigned; the remaining legs stay expected until close_assigned_legs()."""
        cur = self._write("UPDATE tranches SET status='assigned', assigned_legs=? WHERE id=?",
                          (json.dumps(sorted(gone)), tranche_id))
        if cur.rowcount != 1:
            raise KeyError(f"no tranche {tranche_id}")

    def pending_assigned(self) -> list[Tranche]:
        rows = self._db.execute("SELECT * FROM tranches WHERE status='assigned' AND exit_date IS NULL"
                                " ORDER BY id").fetchall()
        return [self._tranche(r) for r in rows]

    def add_assigned_closed(self, tranche_id: int, qty: int, price: float | None,
                            order_id: str | None = None) -> None:
        """Accumulate a partial close; an unknown fill price makes the debit sum NULL (unknown)."""
        cur = self._write("UPDATE tranches SET assigned_closed_qty=assigned_closed_qty+?,"
                          " assigned_debit_sum=assigned_debit_sum+?, exit_order_id=COALESCE(?, exit_order_id)"
                          " WHERE id=? AND status='assigned'",
                          (qty, None if price is None else qty * price, order_id, tranche_id))
        if cur.rowcount != 1:
            raise KeyError(f"no assigned tranche {tranche_id}")

    def close_assigned_legs(self, tranche_id: int, exit_date: date, order_id: str) -> None:
        """Book the exit; exit_debit is the qty-weighted average over all partial closes."""
        cur = self._write("UPDATE tranches SET exit_date=?, exit_debit=assigned_debit_sum/contracts,"
                          " exit_order_id=? WHERE id=? AND status='assigned'",
                          (_iso(exit_date), order_id, tranche_id))
        if cur.rowcount != 1:
            raise KeyError(f"no assigned tranche {tranche_id}")

    # hedges
    def add_hedge(self, date: date, book: str, shares: int, price: float, order_id: str | None) -> None:
        self._write("INSERT INTO hedges(date, book, shares, price, order_id) VALUES(?,?,?,?,?)",
                    (_iso(date), book, shares, price, order_id))

    def hedge_booked(self, order_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM hedges WHERE order_id=?", (order_id,)).fetchone() is not None

    def entry_order_booked(self, order_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM tranches WHERE entry_order_id=?", (order_id,)).fetchone() is not None

    def hedge_shares(self, book: str) -> int:
        r = self._db.execute("SELECT COALESCE(SUM(shares),0) FROM hedges WHERE book=?", (book,)).fetchone()
        return int(r[0])

    # shadow / events / runs
    def add_shadow(self, entry_date: date, signal_date: date, call_symbol: str, put_symbol: str,
                   strike: float, expiry: date, call_bid: float, call_ask: float,
                   put_bid: float, put_ask: float, spy: float) -> None:
        self._write("INSERT OR REPLACE INTO shadow(entry_date, signal_date, call_symbol, put_symbol, strike,"
                    " expiry, call_bid, call_ask, put_bid, put_ask, spy) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (_iso(entry_date), _iso(signal_date), call_symbol, put_symbol, strike, _iso(expiry),
                     call_bid, call_ask, put_bid, put_ask, spy))

    def add_event(self, date: date, kind: str, detail: dict) -> None:
        self._write("INSERT INTO events(date, kind, detail_json) VALUES(?,?,?)",
                    (_iso(date), kind, json.dumps(detail, default=str)))

    def start_run(self, date: date, git_rev: str) -> bool:
        r = self._db.execute("SELECT status FROM runs WHERE date=?", (_iso(date),)).fetchone()
        if r is not None and r["status"] == "done":
            return False
        self._write("INSERT OR REPLACE INTO runs(date, started_at, git_rev, status) VALUES(?,?,?,'started')",
                    (_iso(date), datetime.now(timezone.utc).isoformat(), git_rev))
        return True

    def finish_run(self, date: date, status: str) -> None:
        self._write("UPDATE runs SET status=? WHERE date=?", (status, _iso(date)))

    def last_run_date(self) -> date | None:
        r = self._db.execute("SELECT MAX(date) FROM runs WHERE status='done'").fetchone()
        return _d(r[0])

    # read-only accessors (reporting)
    def all_tranches(self, book: str | None = None) -> list[Tranche]:
        sql, args = "SELECT * FROM tranches", ()
        if book is not None:
            sql, args = sql + " WHERE book=?", (book,)
        return [self._tranche(r) for r in self._db.execute(sql + " ORDER BY id", args).fetchall()]

    def _frame(self, table: str, date_cols: tuple[str, ...], order: str, book: str | None = None) -> pd.DataFrame:
        sql, args = f"SELECT * FROM {table}", ()
        if book is not None:
            sql, args = sql + " WHERE book=?", (book,)
        df = pd.read_sql_query(f"{sql} ORDER BY {order}", self._db, params=args)
        for c in date_cols:
            df[c] = pd.to_datetime(df[c])
        return df

    def entries(self, book: str | None = None) -> pd.DataFrame:
        return self._frame("entries", ("entry_date", "signal_date"), "entry_date, book", book)

    def hedges(self, book: str | None = None) -> pd.DataFrame:
        return self._frame("hedges", ("date",), "date, rowid", book)

    def shadow_rows(self) -> pd.DataFrame:
        return self._frame("shadow", ("entry_date", "signal_date", "expiry"), "entry_date")

    def runs(self) -> pd.DataFrame:
        return self._frame("runs", ("date",), "date")

    def events(self, kind: str | None = None) -> list[dict]:
        sql, args = "SELECT date, kind, detail_json FROM events", ()
        if kind is not None:
            sql, args = sql + " WHERE kind=?", (kind,)
        return [{"date": _d(r["date"]), "kind": r["kind"], "detail": json.loads(r["detail_json"])}
                for r in self._db.execute(sql + " ORDER BY rowid", args).fetchall()]

    # reconciliation
    def expected_positions(self, exclude: frozenset[int] | set[int] = frozenset()) -> dict[str, float]:
        pos: dict[str, float] = {}
        for t in self.open_tranches() + self.pending_assigned():
            if t.id in exclude:
                continue
            f = t.fly
            for sym, sign in ((f.short_call, -1), (f.short_put, -1), (f.long_call, 1), (f.long_put, 1)):
                if sym in t.assigned_legs:
                    continue
                n = t.remaining
                pos[sym] = pos.get(sym, 0) + sign * n
        pos["SPY"] = sum(self.hedge_shares(b) for b in
                         [r[0] for r in self._db.execute("SELECT DISTINCT book FROM hedges")])
        return pos
