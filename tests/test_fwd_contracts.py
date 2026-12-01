from datetime import date, timedelta

import pytest

from volj.alpaca_check import DIV_YIELD, RATE, bs_price
from volj.fwd.broker import Contract, Quote
from volj.fwd.contracts import (Fly, fly_credit, fly_delta, max_loss, mid, option_iv, pick_expiry,
                                pick_fly)


def weekday_count(entry, expiry):
    d, n = entry, 0
    while d < expiry:
        d += timedelta(days=1)
        n += d.weekday() < 5
    return n


def mk(exp, strikes):
    return [Contract(f"{k}{exp:%y%m%d}{kind[0]}", exp, float(k), kind)
            for k in strikes for kind in ("call", "put")]


EXP = date(2026, 12, 31)
CS = (mk(date(2026, 12, 24), [680]) + mk(EXP, range(640, 721)) + mk(date(2027, 1, 2), [680])
      + mk(date(2027, 1, 16), [680]))


def test_pick_expiry_nearest_30d_with_22_sessions():
    assert pick_expiry(CS, date(2026, 12, 1), n_sessions=weekday_count) == EXP


def test_pick_expiry_exit_day_is_strictly_before_expiry():
    # 12-30 has exactly HOLD=21 sessions after 12-01: the 21st-session exit would land on expiry day
    assert weekday_count(date(2026, 12, 1), date(2026, 12, 30)) == 21
    assert pick_expiry(mk(date(2026, 12, 30), [680]), date(2026, 12, 1), weekday_count) is None
    assert pick_expiry(mk(date(2026, 12, 30), [680]) + mk(EXP, [680]), date(2026, 12, 1), weekday_count) == EXP
    for entry in (date(2026, 12, 1), date(2026, 12, 2), date(2027, 1, 4)):
        for e in range(40):
            exp = entry + timedelta(days=e)
            got = pick_expiry(mk(exp, [680]), entry, weekday_count)
            if got:  # the 21st session after entry is strictly before expiry
                assert weekday_count(entry, got) - 21 >= 1


def test_pick_expiry_tie_goes_earlier():
    cs = mk(date(2026, 12, 29), [680]) + mk(date(2027, 1, 2), [680])
    assert pick_expiry(cs, date(2026, 12, 1), weekday_count, hold=5) == date(2026, 12, 29)


def test_pick_expiry_none_when_no_listing_qualifies():
    assert pick_expiry(mk(date(2026, 12, 24), [680]), date(2026, 12, 1), weekday_count) is None
    assert pick_expiry([], date(2026, 12, 1), weekday_count) is None


def test_pick_fly_strikes():
    fly = pick_fly(CS, EXP, spot=680.4)
    assert (fly.k_center, fly.k_call_wing, fly.k_put_wing) == (680, 714, 646)


def test_pick_fly_none_without_center_put():
    cs = [c for c in CS if not (c.kind == "put" and c.strike == 680 and c.expiry == EXP)]
    assert pick_fly(cs, EXP, spot=680.4) is None


def test_pick_fly_none_without_wings():
    assert pick_fly(mk(EXP, [680]), EXP, spot=680.4) is None


@pytest.mark.parametrize("q", [None, Quote(0, 1), Quote(1, 0), Quote(2, 1)])
def test_mid_rejects_bad_quotes(q):
    assert mid(q) is None


def test_mid_ok():
    assert mid(Quote(1, 2)) == 1.5


FLY = Fly(EXP, 680, 714, 646, "SC", "SP", "LC", "LP")


def test_fly_credit_and_max_loss():
    quotes = {"SC": Quote(9.5, 10.5), "SP": Quote(8.5, 9.5), "LC": Quote(0.9, 1.1),
              "LP": Quote(1.4, 1.6)}
    assert fly_credit(FLY, quotes) == pytest.approx(16.5)
    assert max_loss(FLY, 16.5) == pytest.approx(1750.0)
    assert fly_credit(FLY, {**quotes, "LP": None}) is None
    assert fly_credit(FLY, {k: v for k, v in quotes.items() if k != "LP"}) is None


def _q(S, K, T, kind, sig=0.15):
    p = bs_price(S, K, T, RATE, DIV_YIELD, sig, kind)
    return Quote(p - 0.01, p + 0.01)


def test_option_iv_roundtrip():
    p = bs_price(680, 690, 30 / 365, RATE, DIV_YIELD, 0.2, "call")
    assert option_iv(p, 680, 690, 30 / 365, "call") == pytest.approx(0.2, abs=1e-6)


def test_option_iv_raises_below_intrinsic():
    with pytest.raises(ValueError):
        option_iv(0.01, 680, 600, 30 / 365, "call")


def test_fly_delta_near_zero_at_the_money():
    today, S, T = date(2026, 12, 1), 680.0, 30 / 365
    quotes = {"SC": _q(S, 680, T, "call"), "SP": _q(S, 680, T, "put"),
              "LC": _q(S, 714, T, "call"), "LP": _q(S, 646, T, "put")}
    assert abs(fly_delta(FLY, quotes, spot=S, today=today)) < 10


def test_fly_delta_raises_on_missing_quote():
    with pytest.raises(ValueError):
        fly_delta(FLY, {}, 680.0, date(2026, 12, 1))


def test_fly_legs_open_close_sides():
    assert [l.side for l in FLY.legs(opening=True)] == ["sell", "sell", "buy", "buy"]
    assert [l.side for l in FLY.legs(opening=False)] == ["buy", "buy", "sell", "sell"]
    assert [l.symbol for l in FLY.legs(True)] == FLY.symbols() == ["SC", "SP", "LC", "LP"]
