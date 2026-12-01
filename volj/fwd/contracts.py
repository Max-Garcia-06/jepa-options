"""Pure functions: choose expiry/strikes, price and size the iron butterfly, compute its delta."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

from scipy.optimize import brentq

from volj.alpaca_check import DIV_YIELD, RATE, bs_delta, bs_price
from volj.config_fwd import HOLD, TARGET_DTE, WING_PCT
from volj.fwd.broker import Contract, Leg, Quote


@dataclass(frozen=True)
class Fly:
    """Short iron butterfly: sell center call+put, buy wing call+put."""
    expiry: date
    k_center: float
    k_call_wing: float
    k_put_wing: float
    short_call: str
    short_put: str
    long_call: str
    long_put: str

    def legs(self, opening: bool) -> list[Leg]:
        open_sides = ("sell", "sell", "buy", "buy")
        sides = open_sides if opening else tuple("buy" if s == "sell" else "sell" for s in open_sides)
        return [Leg(sym, side) for sym, side in zip(self.symbols(), sides)]

    def symbols(self) -> list[str]:
        return [self.short_call, self.short_put, self.long_call, self.long_put]


def pick_expiry(contracts: list[Contract], entry: date, n_sessions: Callable[[date, date], int],
                hold: int = HOLD, target_dte: int = TARGET_DTE) -> date | None:
    target = entry + timedelta(days=target_dte)
    # hold + 1: the exit session (hold sessions after entry) must fall strictly before expiry day
    ok = [e for e in {c.expiry for c in contracts} if n_sessions(entry, e) >= hold + 1]
    if not ok:
        return None
    return min(ok, key=lambda e: (abs((e - target).days), e))


def pick_fly(contracts: list[Contract], expiry: date, spot: float,
             wing_pct: float = WING_PCT) -> Fly | None:
    calls = {c.strike: c for c in contracts if c.expiry == expiry and c.kind == "call"}
    puts = {c.strike: c for c in contracts if c.expiry == expiry and c.kind == "put"}
    center = float(round(spot))
    if center not in calls or center not in puts:
        return None
    up = [k for k in calls if k > center]
    dn = [k for k in puts if k < center]
    if not up or not dn:
        return None
    kc = min(up, key=lambda k: (abs(k - spot * (1 + wing_pct)), k))
    kp = min(dn, key=lambda k: (abs(k - spot * (1 - wing_pct)), k))
    return Fly(expiry, center, kc, kp, calls[center].symbol, puts[center].symbol,
               calls[kc].symbol, puts[kp].symbol)


def mid(q: Quote | None) -> float | None:
    if q is None or q.bid <= 0 or q.ask <= 0 or q.ask < q.bid:
        return None
    return (q.bid + q.ask) / 2


def fly_credit(fly: Fly, quotes: dict[str, Quote]) -> float | None:
    m = {s: mid(quotes.get(s)) for s in fly.symbols()}
    if any(v is None for v in m.values()):
        return None
    return m[fly.short_call] + m[fly.short_put] - m[fly.long_call] - m[fly.long_put]


def max_loss(fly: Fly, credit: float) -> float:
    width = max(fly.k_call_wing - fly.k_center, fly.k_center - fly.k_put_wing)
    return (width - credit) * 100


def option_iv(price: float, S: float, K: float, T: float, kind: str) -> float:
    def f(sig):
        return bs_price(S, K, T, RATE, DIV_YIELD, sig, kind) - price
    try:
        return brentq(f, 1e-4, 5.0)
    except ValueError as e:
        raise ValueError(f"cannot solve IV: price={price} S={S} K={K} T={T} {kind}") from e


def fly_delta(fly: Fly, quotes: dict[str, Quote], spot: float, today: date) -> float:
    """Net delta in SPY shares of ONE short fly, from per-leg IV at quote mid."""
    T = (fly.expiry - today).days / 365
    if T <= 0:
        raise ValueError("expiry not after today")
    legs = [(fly.short_call, fly.k_center, "call", -1), (fly.short_put, fly.k_center, "put", -1),
            (fly.long_call, fly.k_call_wing, "call", 1), (fly.long_put, fly.k_put_wing, "put", 1)]
    total = 0.0
    for sym, k, kind, sign in legs:
        m = mid(quotes.get(sym))
        if m is None:
            raise ValueError(f"no usable mid for {sym}")
        iv = option_iv(m, spot, k, T, kind)
        total += sign * bs_delta(spot, k, T, RATE, DIV_YIELD, iv, kind)
    return total * 100
