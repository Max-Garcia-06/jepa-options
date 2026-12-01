"""Order submission and settlement for the daily job (mixed into run._Day).

Every order is submitted and settled in its own try/except: a broker error on one order is logged
(`order_error`), notified and skipped, so the other orders in the batch are still polled, cancelled
and booked. A duplicate client_order_id (rerun after a crash) adopts the existing order instead.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from volj.config_fwd import ENTRY_CANCEL_ET, ENTRY_SUBMIT_ET, NO_ORDERS_AFTER_ET, ORDER_PREFIX
from volj.fwd.broker import DuplicateOrder

ET = ZoneInfo("America/New_York")
TERMINAL = ("filled", "canceled", "expired", "rejected")


def at(day: date, hm: tuple[int, int]) -> datetime:
    return datetime.combine(day, time(*hm), tzinfo=ET)


class OrderMixin:
    """Needs self.b (Broker), self.led, self.today, self.dry, self.s, self.ev(), self.notify()."""

    def late(self) -> bool:
        return self.b.now() >= at(self.today, NO_ORDERS_AFTER_ET)

    def order_error(self, cid: str, e: Exception) -> None:
        self.ev("order_error", {"client_order_id": cid, "error": repr(e)})
        self.notify(f"fwd: order {cid} failed: {e!r}")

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
        deadline = min(self.b.now() + timedelta(seconds=60), at(self.today, NO_ORDERS_AFTER_ET))
        while True:
            st = self.b.order(oid)
            if st.status in TERMINAL:
                return st
            if self.b.now() >= deadline:
                break
            self.b.sleep_until(min(self.b.now() + timedelta(seconds=5), deadline))
        self.b.cancel(oid)
        return self.settled(oid)

    def submit(self, fn, *args, cid: str):
        """Order id, or None if nothing was placed. A duplicate id adopts the existing order."""
        try:
            return fn(*args, cid)
        except DuplicateOrder as e:
            try:
                found = self.b.order_by_client_id(cid)
            except Exception as e2:
                self.order_error(cid, e2)
                found = None
            self.ev("duplicate_order", {"client_order_id": cid, "error": str(e), "adopted": found is not None})
            self.notify(f"fwd: duplicate order {cid}; " + ("adopting the existing order" if found else "not found"))
            return found[0] if found else None
        except Exception as e:
            self.order_error(cid, e)
            return None

    def stock_trade(self, book: str, qty: int, cid: str, spot: float, kind: str) -> int:
        """Submit a SPY order and book the shares actually filled; returns filled shares (signed)."""
        if self.late():
            self.ev("late_skip", {"what": kind, "book": book, "qty": qty})
            return 0
        oid = self.submit(self.b.submit_stock, qty, cid=cid)
        if oid is None:
            return 0
        try:
            f = self.finish_order(oid).filled_qty
        except Exception as e:
            self.order_error(cid, e)
            return 0
        if self.led.hedge_booked(oid):  # adopted order already counted by a crashed earlier run
            self.ev("already_booked", {"what": kind, "order_id": oid})
            return 0
        signed = int(f if qty > 0 else -f)
        if f:
            self.led.add_hedge(self.today, book, signed, spot, oid)
        self.s.setdefault("stock_trades", []).append({"kind": kind, "book": book, "cid": cid, "id": oid,
                                                      "qty": qty, "filled": signed, "price": spot})
        if f < abs(qty):
            self.ev("hedge_pending", {"book": book, "kind": kind, "filled": f, "of": abs(qty)})
        return signed

    def close_assigned(self) -> None:
        """Market-close the surviving legs of assigned tranches (retried each run until filled)."""
        for t in self.led.pending_assigned():
            if t.id in self.expired:
                continue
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
            try:
                st = self.finish_order(oid)
                if t.exit_order_id == oid:  # already counted by a crashed earlier run
                    self.ev("already_booked", {"what": "assign_close", "order_id": oid})
                    continue
                if st.filled_qty:
                    self.led.add_assigned_closed(t.id, st.filled_qty, st.filled_avg_price, oid)
                if st.filled_qty >= todo:
                    self.led.close_assigned_legs(t.id, self.today, oid)
                else:
                    self.ev("assign_close_unfilled", {"tranche": t.id, "filled": st.filled_qty, "of": todo})
                    self.notify(f"fwd: assigned tranche {t.id} legs not fully closed ({st.filled_qty}/{todo})")
            except Exception as e:
                self.order_error(cid, e)

    def _still_live(self, o) -> bool:
        try:
            st = self.b.order(o["id"])
        except Exception as e:
            self.order_error(o["cid"], e)
            return False
        return st.filled_qty < o["qty"] and st.status not in TERMINAL

    def execute(self, orders, fly, credit, sig, w) -> None:
        b, today = self.b, self.today
        if not orders:
            return
        b.sleep_until(at(today, ENTRY_SUBMIT_ET))
        for o in orders:
            o["id"], o["filled"], o["fill_price"] = None, 0, None
            if self.late():
                o["late"] = True
                if o["kind"] == "entry":
                    self.rec(o["book"], sig, o["weight"], o["qty"], "skipped", "late")
                else:
                    self.ev("late_skip", {"what": "exit", "tranche": o["t"].id})
                continue
            o["id"] = self.submit(b.submit_mleg, o["legs"], o["qty"], o["net_credit"], cid=o["cid"])
        live = [o for o in orders if o["id"]]
        cutoff = at(today, ENTRY_CANCEL_ET)
        while live and b.now() < cutoff:
            live = [o for o in live if self._still_live(o)]
            if live:
                b.sleep_until(min(b.now() + timedelta(seconds=30), cutoff))
        for o in live:
            try:
                b.cancel(o["id"])
            except Exception as e:
                self.order_error(o["cid"], e)
        for o in orders:
            try:
                st = self.settled(o["id"]) if o["id"] else None
                o["filled"] = st.filled_qty if st else 0
                o["fill_price"] = st.filled_avg_price if st else None
                if not o.get("late"):
                    (self.settle_entry if o["kind"] == "entry" else self.settle_exit)(o, st, fly, credit, sig)
            except Exception as e:
                self.order_error(o["cid"], e)

    def settle_entry(self, o, st, fly, credit, sig) -> None:
        bk, n, f = o["book"], o["qty"], o["filled"]
        if not o["id"]:
            self.s["books"][bk] = "no_order"
            return
        if f > 0 and not self.led.entry_order_booked(o["id"]):
            self.led.add_tranche(bk, sig, self.today, fly, f, st.filled_avg_price or credit, credit, o["id"])
        status = "unfilled" if f == 0 else "filled" if f >= n else "partial"
        self.s["books"][bk] = status
        self.led.record_entry_if_absent(bk, self.today, sig, o["weight"], f if f else n, status,
                                        "unfilled" if f == 0 else None)

    def settle_exit(self, o, st, *_) -> None:
        """Book exit fills against the tranche; a partial fill leaves only the remainder to retry."""
        t, f = o["t"], o["filled"]
        if not o["id"]:
            return
        if t.exit_order_id == o["id"]:  # already counted by a crashed earlier run
            self.ev("already_booked", {"what": "exit", "order_id": o["id"]})
        elif f > 0:
            price = st.filled_avg_price if st.filled_avg_price is not None else o["debit"]
            self.led.add_exit_closed(t.id, f, price, o["id"])
            if t.exit_closed + f >= t.contracts:
                self.led.finish_exit(t.id, self.today, o["id"])
            else:
                self.ev("exit_partial", {"tranche": t.id, "filled": f, "closed": t.exit_closed + f,
                                         "of": t.contracts})
                self.notify(f"fwd: partial exit tranche {t.id} ({t.exit_closed + f}/{t.contracts}); "
                            "retrying the remainder next run")
        else:
            self.ev("exit_unfilled", {"tranche": t.id})
