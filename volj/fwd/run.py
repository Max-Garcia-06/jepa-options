"""Daily job: reconcile, exit, enter (always-short + HAR), hedge, log. Places paper orders."""

import json
import subprocess
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from volj.config_fwd import (AS_BASE, BOOKS, BP_FLOOR_FRAC, ENTRY_CANCEL_ET, ENTRY_SUBMIT_ET,
                             HAR_BASE, HOLD, NO_ORDERS_AFTER_ET, ORDER_PREFIX, RUN_OPEN_ET,
                             TARGET_DTE)
from volj.data.fetch import fetch_cboe, fetch_spx
from volj.fwd.broker import Broker, DuplicateOrder
from volj.fwd.contracts import fly_credit, fly_delta, max_loss, pick_expiry, pick_fly
from volj.fwd.ledger import Ledger
from volj.fwd.signal import HarModel, StaleInput, har_weight

ET = ZoneInfo("America/New_York")
ONE = timedelta(days=1)
TERMINAL = ("filled", "canceled", "expired", "rejected")


def load_live_inputs(cache_dir: Path) -> tuple[pd.Series, pd.Series]:
    """Fresh (SPX, VIX); refreshes only the live cache dir, never data/raw."""
    return fetch_spx(Path(cache_dir), refresh=True), fetch_cboe("VIX", Path(cache_dir), refresh=True)


def notify_mac(msg: str) -> None:
    try:
        subprocess.run(["osascript", "-e", f"display notification {json.dumps(msg, ensure_ascii=False)} with title \"jepa fwd\""],
                       check=False, timeout=10, capture_output=True)
    except Exception:
        pass


def _at(day: date, hm: tuple[int, int]) -> datetime:
    return datetime.combine(day, time(*hm), tzinfo=ET)


class _Day:
    def __init__(self, broker: Broker, ledger: Ledger, today: date, out_dir: Path, dry: bool,
                 notify: Callable[[str], None]):
        self.b, self.led, self.today, self.out, self.dry, self.notify = broker, ledger, today, Path(out_dir), dry, notify
        self.s: dict = {"date": today.isoformat(), "status": None, "dry_run": dry, "books": {},
                        "orders": [], "events": []}

    # --- writers (all ledger writes go through here so dry_run writes nothing) ---
    def ev(self, kind: str, detail: dict) -> None:
        self.s["events"].append({"kind": kind, **detail})
        if not self.dry:
            self.led.add_event(self.today, kind, detail)

    def rec(self, book, sig, w, n, status, reason=None) -> None:
        self.s["books"][book] = f"{status}/{reason}" if reason else status
        if not self.dry:
            self.led.record_entry_if_absent(book, self.today, sig, w, n, status, reason)

    def prev_session(self, d: date) -> date:
        ss = self.b.sessions(d - timedelta(days=10), d - ONE)
        return ss[-1] if ss else d - ONE

    def skip_all(self, reason: str) -> None:
        for book in BOOKS:
            self.rec(book, self.prev_session(self.today), 0.0, 0, "skipped", reason)

    def finish(self, status: str, overwrite: bool = False) -> dict:
        self.s["status"] = status
        if status != "already_ran":
            p = self.out / "runs" / f"{self.today}.json"
            if overwrite or not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(self.s, indent=2, default=str))
        return self.s

    def late(self) -> bool:
        return self.b.now() >= _at(self.today, NO_ORDERS_AFTER_ET)

    def settled(self, oid: str):
        """Re-read after a cancel until the order is terminal (bounded: 5 x 2 s)."""
        for _ in range(5):
            st = self.b.order(oid)
            if st.status in TERMINAL:
                return st
            self.b.sleep_until(self.b.now() + timedelta(seconds=2))
        return self.b.order(oid)

    def finish_order(self, oid: str):
        """Poll a stock order to a terminal status (60 s or the 15:58 cutoff); else cancel and settle."""
        deadline = min(self.b.now() + timedelta(seconds=60), _at(self.today, NO_ORDERS_AFTER_ET))
        while True:
            st = self.b.order(oid)
            if st.status in TERMINAL:
                return st
            if self.b.now() >= deadline:
                break
            self.b.sleep_until(min(self.b.now() + timedelta(seconds=5), deadline))
        self.b.cancel(oid)
        return self.settled(oid)

    def stock_trade(self, book: str, qty: int, cid: str, spot: float, kind: str) -> int:
        """Submit a SPY order and book the shares actually filled; returns filled shares (signed)."""
        if self.late():
            self.ev("late_skip", {"what": kind, "book": book, "qty": qty})
            return 0
        oid = self.submit(self.b.submit_stock, qty, cid=cid)
        if oid is None:
            return 0
        f = self.finish_order(oid).filled_qty
        signed = int(f if qty > 0 else -f)
        if f:
            self.led.add_hedge(self.today, book, signed, spot, oid)
        self.s.setdefault("stock_trades", []).append({"kind": kind, "book": book, "cid": cid, "id": oid,
                                                      "qty": qty, "filled": signed, "price": spot})
        if f < abs(qty):
            self.ev("hedge_pending", {"book": book, "kind": kind, "filled": f, "of": abs(qty)})
        return signed

    def submit(self, fn, *args, cid: str):
        try:
            return fn(*args, cid)
        except DuplicateOrder as e:
            self.ev("duplicate_order", {"client_order_id": cid, "error": str(e)})
            self.notify(f"fwd: duplicate order {cid}; not re-entering")
            return None

    # --- steps ---
    def missed(self, last: date | None) -> None:
        if last is None:
            return
        for d in self.b.sessions(last + ONE, self.today - ONE):
            for book in BOOKS:
                self.rec_at(d, book)

    def rec_at(self, d: date, book: str) -> None:
        if not self.dry:
            self.led.record_entry_if_absent(book, d, self.prev_session(d), 0.0, 0, "skipped", "missed")
        self.s["events"].append({"kind": "missed", "book": book, "date": d.isoformat()})

    def reconcile(self) -> None:
        self.detect_assignment()
        self.close_assigned()

    def close_assigned(self) -> None:
        """Market-close the surviving legs of assigned tranches (retried each run until filled)."""
        for t in self.led.pending_assigned():
            legs = [lg for lg in t.fly.legs(opening=False) if lg.symbol not in t.assigned_legs]
            if self.dry:
                self.ev("assign_close_pending", {"tranche": t.id})
                continue
            if self.late():
                self.ev("late_skip", {"what": "assign_close", "tranche": t.id})
                continue
            cid = f"{ORDER_PREFIX[t.book]}{self.today}-assign-close-{t.id}"
            todo = t.contracts - t.assigned_closed
            oid = self.submit(self.b.submit_mleg, legs, todo, None, cid=cid)
            if oid is None:
                continue
            st = self.finish_order(oid)
            if st.filled_qty:
                self.led.add_assigned_closed(t.id, st.filled_qty, st.filled_avg_price)
            if st.filled_qty >= todo:
                self.led.close_assigned_legs(t.id, self.today, oid)
            else:
                self.ev("assign_close_unfilled", {"tranche": t.id, "filled": st.filled_qty, "of": todo})
                self.notify(f"fwd: assigned tranche {t.id} legs not fully closed ({st.filled_qty}/{todo})")

    def detect_assignment(self) -> None:
        exp, act = self.led.expected_positions(), self.b.positions()
        diffs = {s: {"expected": e, "actual": act.get(s, 0.0)} for s, e in exp.items()
                 if act.get(s, 0.0) != e}
        unknown = {s: q for s, q in act.items() if s not in exp}
        if diffs or unknown:
            self.ev("reconcile_mismatch", {"diffs": diffs, "unknown_symbols": unknown})
        gone = {s for s, d in diffs.items() if s != "SPY" and exp[s] < 0 and d["actual"] > exp[s]}
        hit = [t for t in self.led.open_tranches() if {t.fly.short_call, t.fly.short_put} & gone]
        if not (hit and "SPY" in diffs):  # not explained by a missing short option: report only
            if diffs or unknown:
                self.notify(f"fwd: reconcile mismatch {sorted(diffs)} unknown={sorted(unknown)}")
            return
        qty = int(round(exp["SPY"] - act.get("SPY", 0.0)))
        self.ev("assignment", {"tranches": [t.id for t in hit], "symbols": sorted(gone), "spy_trade": qty})
        self.notify(f"fwd: assignment suspected, tranches {[t.id for t in hit]}")
        if self.dry:
            return
        for t in hit:
            self.led.assign_tranche(t.id, [x for x in (t.fly.short_call, t.fly.short_put) if x in gone])
        # Keep the ledger's SPY equal to the account: book the shares delivered by assignment
        # (actual - expected, at spot) and the offsetting trade, both under the owning book.
        book, spot = hit[0].book, self.b.spy_price()
        delivered = int(round(act.get("SPY", 0.0) - exp["SPY"]))
        if delivered:
            self.led.add_hedge(self.today, book, delivered, spot, None)
        if qty:
            self.stock_trade(book, qty, f"fwd-{self.today}-assign", spot, "assignment")

    def plan_exits(self) -> list[dict]:
        out = []
        for t in self.led.open_tranches():
            if len(self.b.sessions(t.entry_date + ONE, self.today)) >= HOLD:
                out.append({"kind": "exit", "book": t.book, "t": t, "qty": t.contracts,
                            "cid": f"{ORDER_PREFIX[t.book]}{self.today}-close-{t.id}"})
        return out

    def run(self, last, inputs, model: HarModel) -> None:
        today, b = self.today, self.b
        sig = self.prev_session(today)
        self.missed(last)
        self.reconcile()
        exits = self.plan_exits()
        acct = b.account()
        self.s["account"] = {"equity": acct.equity, "options_bp": acct.options_bp}
        # signal: StaleInput (or an inputs failure) skips only HAR
        w = None
        try:
            spx, vix = inputs()
            w = har_weight(model, spx, vix, pd.Timestamp(sig))
        except StaleInput as e:
            self.ev("stale_input", {"error": str(e)})
        except Exception as e:
            self.ev("inputs_error", {"error": repr(e)})
        self.s["signal"] = {"date": sig.isoformat(), "weight": w}
        active = [bk for bk in BOOKS if not self.led.entry_exists(bk, today)]
        if "har" in active and w is None:
            self.rec("har", sig, 0.0, 0, "skipped", "stale_input")
            active.remove("har")
        # contracts
        spot = b.spy_price()
        cs = b.list_contracts(today + timedelta(days=TARGET_DTE - 10), today + timedelta(days=TARGET_DTE + 20),
                              spot * 0.9, spot * 1.1)
        expiry = pick_expiry(cs, today, lambda a, e: len(b.sessions(a + ONE, e)))
        fly = pick_fly(cs, expiry, spot) if expiry else None
        if fly is None:
            for bk in active:
                self.rec(bk, sig, w if bk == "har" else 1.0, 0, "skipped", "no_contract")
            active = []
        syms = (fly.symbols() if fly else []) + [s for x in exits for s in x["t"].fly.symbols()]
        q = b.quotes(sorted(set(syms)))
        credit = fly_credit(fly, q) if fly else None
        if fly and fly.short_call in q and fly.short_put in q and not self.dry:
            c, p = q[fly.short_call], q[fly.short_put]
            self.s["shadow"] = {"call": fly.short_call, "put": fly.short_put, "strike": fly.k_center,
                                "expiry": fly.expiry.isoformat(), "call_bid_ask": [c.bid, c.ask],
                                "put_bid_ask": [p.bid, p.ask], "spy": spot}
            self.led.add_shadow(today, sig, fly.short_call, fly.short_put, fly.k_center, fly.expiry,
                                c.bid, c.ask, p.bid, p.ask, spot)
        orders = self.plan_orders(exits, active, fly, credit, q, w, sig)
        self.summarize(orders)
        if not self.dry:
            self.execute(orders, fly, credit, sig, w)
            self.summarize(orders)
        self.hedge()

    def summarize(self, orders) -> None:
        keys = ("kind", "book", "qty", "cid", "net_credit", "id", "filled", "fill_price")
        self.s["orders"] = [{k: o.get(k) for k in keys} for o in orders]

    def plan_orders(self, exits, active, fly, credit, q, w, sig) -> list[dict]:
        orders = []
        for x in exits:
            t = x["t"]
            debit = fly_credit(t.fly, q)
            last = (t.expiry - self.today).days <= 1 or not self.b.sessions(
                self.today + ONE, t.expiry - ONE)
            if debit is None and not last:
                self.ev("exit_no_quote", {"tranche": t.id})
                continue
            x.update(legs=t.fly.legs(opening=False), debit=debit,
                     net_credit=None if (last or debit is None) else -max(debit, 0.01))
            orders.append(x)
        if credit is None:
            for bk in active:
                self.rec(bk, sig, w if bk == "har" else 1.0, 0, "skipped", "no_quote")
            return orders
        acct = self.b.account()
        bp = acct.options_bp
        for bk in active:
            wt = 1.0 if bk == "always_short" else w
            n = AS_BASE if bk == "always_short" else round(HAR_BASE * w)
            if n == 0:
                self.rec(bk, sig, wt, 0, "zero", "zero_contracts")
            elif bp - n * max_loss(fly, credit) < BP_FLOOR_FRAC * acct.equity:
                self.rec(bk, sig, wt, n, "skipped", "insufficient_bp")
            else:
                bp -= n * max_loss(fly, credit)
                self.s["books"][bk] = "planned"
                orders.append({"kind": "entry", "book": bk, "qty": n, "weight": wt, "legs": fly.legs(True),
                               "net_credit": credit, "cid": f"{ORDER_PREFIX[bk]}{self.today}-open"})
        return orders

    def execute(self, orders, fly, credit, sig, w) -> None:
        b, today = self.b, self.today
        if not orders:
            return
        b.sleep_until(_at(today, ENTRY_SUBMIT_ET))
        for o in orders:
            if self.late():
                o["id"], o["late"] = None, True
                if o["kind"] == "entry":
                    self.rec(o["book"], sig, o["weight"], o["qty"], "skipped", "late")
                else:
                    self.ev("late_skip", {"what": "exit", "tranche": o["t"].id})
                continue
            o["id"] = self.submit(b.submit_mleg, o["legs"], o["qty"], o["net_credit"], cid=o["cid"])
        live = [o for o in orders if o["id"]]
        cutoff = _at(today, ENTRY_CANCEL_ET)
        while live and b.now() < cutoff:
            live = [o for o in live if (st := b.order(o["id"])).filled_qty < o["qty"]
                    and st.status not in TERMINAL]
            if live:
                b.sleep_until(min(b.now() + timedelta(seconds=30), cutoff))
        for o in live:
            b.cancel(o["id"])
        for o in orders:
            st = self.settled(o["id"]) if o["id"] else None
            o["filled"] = st.filled_qty if st else 0
            o["fill_price"] = st.filled_avg_price if st else None
            if not o.get("late"):
                (self.settle_entry if o["kind"] == "entry" else self.settle_exit)(o, st, fly, credit, sig)

    def settle_entry(self, o, st, fly, credit, sig) -> None:
        bk, n, f = o["book"], o["qty"], o["filled"]
        if f > 0:
            self.led.add_tranche(bk, sig, self.today, fly, f, st.filled_avg_price or credit, credit, o["id"])
        status = "unfilled" if f == 0 else "filled" if f >= n else "partial"
        self.s["books"][bk] = status
        if o["id"]:
            self.led.record_entry_if_absent(bk, self.today, sig, o["weight"], f if f else n, status,
                                            "unfilled" if f == 0 else None)
        else:
            self.s["books"][bk] = "duplicate_order"

    def settle_exit(self, o, st, *_) -> None:
        t, f = o["t"], o["filled"]
        if f >= o["qty"]:
            self.led.close_tranche(t.id, self.today, st.filled_avg_price or o["debit"] or 0.0, o["id"])
        elif f > 0:
            self.ev("exit_partial", {"tranche": t.id, "filled": f, "of": o["qty"]})
            self.notify(f"fwd: partial exit tranche {t.id} ({f}/{o['qty']}); needs manual action")
        elif o["id"]:
            self.ev("exit_unfilled", {"tranche": t.id})

    def hedge(self) -> None:
        today = self.today
        spot = self.b.spy_price()
        tr = self.led.open_tranches()
        q = self.b.quotes(sorted({s for t in tr for s in t.fly.symbols()}))
        for bk in BOOKS:
            try:
                target = -round(sum(t.contracts * fly_delta(t.fly, q, spot, today)
                                    for t in tr if t.book == bk))
            except ValueError as e:
                self.ev("hedge_skipped", {"book": bk, "error": str(e)})
                continue
            delta = target - self.led.hedge_shares(bk)
            self.s.setdefault("hedges", {})[bk] = {"target": target, "trade": delta}
            if delta == 0 or self.dry:
                continue
            self.stock_trade(bk, delta, f"{ORDER_PREFIX[bk]}{today}-hedge", spot, "hedge")


def run_day(broker: Broker, ledger: Ledger, model: HarModel,
            inputs: Callable[[], tuple[pd.Series, pd.Series]], out_dir: Path, git_rev: str,
            dry_run: bool = False, notify: Callable[[str], None] = notify_mac) -> dict:
    now = broker.now()
    today = now.date()
    d = _Day(broker, ledger, today, out_dir, dry_run, notify)
    sess = broker.session(today)
    if sess is None:
        return d.finish("closed")
    if sess.close.astimezone(ET).time() != time(16, 0):
        d.skip_all("early_close")
        return d.finish("early_close")
    if now < _at(today, RUN_OPEN_ET):
        d.s["status"] = "too_early"  # records nothing: the in-window run must still be able to trade
        return d.s
    if now >= _at(today, NO_ORDERS_AFTER_ET):
        d.skip_all("late")
        return d.finish("late")
    if not broker.account().is_paper:
        raise RuntimeError("refusing: not a paper account")
    last = ledger.last_run_date()
    if not ledger.start_run(today, git_rev):
        return d.finish("already_ran")
    try:
        d.run(last, inputs, model)
    except Exception as e:
        d.s["error"] = repr(e)
        d.ev("error", {"error": repr(e)})
        ledger.finish_run(today, "dry_run" if dry_run else "error")
        notify(f"fwd run {today} failed: {e!r}")
        d.finish("error", overwrite=True)
        raise
    ledger.finish_run(today, "dry_run" if dry_run else "done")
    return d.finish("dry_run" if dry_run else "done", overwrite=True)
