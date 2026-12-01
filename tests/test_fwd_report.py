from datetime import date

import numpy as np
import pandas as pd
import pytest

from tests.fwd_fakes import FakeBroker
from volj.alpaca_check import bs_price, hedged_short_straddle_pnl, vega_scale
from volj.fwd.contracts import Fly
from volj.fwd.ledger import Ledger
from volj.fwd.report import (book_pnl, build_report, checkpoint_verdict, proxy_pnl,
                             shadow_straddle_pnl)

D = [date(2026, 12, 1) + pd.Timedelta(days=i) for i in range(4)]  # Tue..Fri calendar days
IDX = pd.DatetimeIndex(D)
FLY = Fly(date(2027, 1, 15), 600.0, 610.0, 590.0, "SC", "SP", "LC", "LP")


def s(vals, idx=IDX):
    return pd.Series(vals, index=idx, dtype=float)


@pytest.fixture
def L(tmp_path):
    return Ledger(tmp_path / "l.sqlite")


def fly_bars(values):
    """Leg bars so that fly value (sc+sp-lc-lp) equals `values`."""
    v = np.asarray(values, dtype=float)
    return {"SC": s(v), "SP": s(np.zeros(len(v))), "LC": s(np.zeros(len(v))), "LP": s(np.zeros(len(v)))}


def test_book_pnl_short_fly_gains_when_value_falls(L):
    tid = L.add_tranche("har", D[0], D[1], FLY, 10, 16.5, 16.4, "o")
    L.close_tranche(tid, D[3], 10.0, "x")
    bars = fly_bars([20, 16.5, 13, 12])
    pnl = book_pnl(L, bars, s([600] * 4), "har")
    assert list(pnl.index) == list(IDX[1:])
    assert pnl.sum() == pytest.approx(6500.0)
    assert pnl.iloc[0] == 0.0 and pnl.iloc[1] == pytest.approx(3500.0)  # 16.5 -> 13
    assert pnl.iloc[2] == pytest.approx(3000.0)  # 13 -> exit debit 10 (not the 12 close)
    assert book_pnl(L, bars, s([600] * 4), "always_short").abs().sum() == 0.0


def test_unknown_exit_marks_to_last_close(L):
    tid = L.add_tranche("har", D[0], D[1], FLY, 1, 16.5, 16.4, "o")
    L.close_tranche(tid, D[3], 10.0, "x")
    L._db.execute("UPDATE tranches SET exit_debit=NULL"); L._db.commit()
    pnl = book_pnl(L, fly_bars([20, 16.5, 13, 12]), s([600] * 4), "har")
    assert pnl.sum() == pytest.approx((16.5 - 12) * 100)


def test_hedge_pnl_uses_prior_shares(L):
    L.add_tranche("har", D[0], D[0], FLY, 1, 10, 10, "o")  # sets the start date; flat fly value
    L.add_hedge(D[1], "har", 100, 605.0, "h")
    L.add_hedge(D[2], "har", -40, 610.0, "h")
    spy = s([600, 605, 610, 600])
    pnl = book_pnl(L, fly_bars([10] * 4), spy, "har")
    # day1: no prior shares; day2: 100 * 5; day3: 60 * -10
    assert list(pnl.round(6)) == [0.0, 0.0, 500.0, -600.0]


def _straddle_world(L, n=30):
    idx = pd.bdate_range("2026-12-01", periods=n)
    rng = np.random.default_rng(0)
    spy = pd.Series(600 + np.cumsum(rng.normal(0, 3, n)), index=idx)
    expiry = idx[-1]
    K = 600.0
    call = pd.Series([bs_price(spy[d], K, max((expiry - d).days, 1) / 365, 0.04, 0.013, 0.16, "call") for d in idx], index=idx)
    put = pd.Series([bs_price(spy[d], K, max((expiry - d).days, 1) / 365, 0.04, 0.013, 0.16, "put") for d in idx], index=idx)
    L.add_shadow(idx[0].date(), date(2026, 11, 30), "CALL", "PUT", K, expiry.date(), 1, 1, 1, 1, spy.iloc[0])
    return {"CALL": call, "PUT": put, "SPY": spy}, spy, call, put, expiry, K, idx


def test_shadow_matches_run_check_formula(L):
    bars, spy, call, put, expiry, K, idx = _straddle_world(L)
    got = shadow_straddle_pnl(L, bars, spy)
    raw = hedged_short_straddle_pnl(call, put, spy, K, expiry, hold=21)
    sc = vega_scale(spy.iloc[0], K, (expiry - idx[0]).days / 365, call.iloc[0] + put.iloc[0])
    pd.testing.assert_series_equal(got.reindex(raw.index), raw * sc / 21, check_names=False)


def test_shadow_skips_entries_without_bars(L):
    bars, spy, *_ = _straddle_world(L)
    del bars["PUT"]
    assert shadow_straddle_pnl(L, bars, spy).abs().sum() == 0.0


def test_proxy_pnl_uses_shadow_signal_dates(L):
    _, spy, *_ = _straddle_world(L)
    spx = pd.Series(4000 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, .01, 40))),
                    index=pd.bdate_range("2026-11-25", periods=40))
    vix = pd.Series(18.0, index=spx.index)
    p = proxy_pnl(L, spx, vix)
    assert p.index.equals(spx.index) and p.abs().sum() > 0
    assert p.loc[:"2026-11-30"].abs().sum() == 0.0  # nothing before entry day after signal 11-30
    assert proxy_pnl(L, spx, vix, signal_dates=[]).abs().sum() == 0.0


def rep(corr=0.9, har_sharpe=1.0, as_sharpe=0.5, har_dd=5.0, em_dd=10.0):
    return {"fidelity": {"daily_corr": corr},
            "books": {"har": {"sharpe": har_sharpe, "max_dd": har_dd},
                      "always_short": {"sharpe": as_sharpe, "max_dd": 99.0}},
            "exposure_matched_as": {"sharpe": as_sharpe, "max_dd": em_dd}}


def test_checkpoint_verdict_thresholds():
    assert checkpoint_verdict(rep(corr=0.71), 100, 90)["mechanics_ok"] is True
    assert checkpoint_verdict(rep(corr=0.69), 100, 90)["mechanics_ok"] is False
    assert checkpoint_verdict(rep(corr=0.9), 100, 89)["mechanics_ok"] is False
    assert checkpoint_verdict(rep(corr=float("nan")), 100, 100)["mechanics_ok"] is False
    assert checkpoint_verdict(rep(), 0, 0)["mechanics_ok"] is False
    assert checkpoint_verdict(rep(), 100, 90)["note"] == "6 months is underpowered; not proof"


def test_keep_watching_uses_exposure_matched_drawdown():
    # HAR dd 5 beats exposure-matched 10 even though raw AS dd (99) is larger and irrelevant
    assert checkpoint_verdict(rep(har_dd=5, em_dd=10), 10, 10)["keep_watching"] is True
    assert checkpoint_verdict(rep(har_dd=11, em_dd=10), 10, 10)["keep_watching"] is False
    assert checkpoint_verdict(rep(har_sharpe=0.4), 10, 10)["keep_watching"] is False


def _broker_with(bars, days):
    b = FakeBroker()
    b.bars = bars
    b.sessions = lambda start, end: [d for d in days if start <= d <= end]
    return b


def test_report_counts_skips_by_reason(L):
    L.record_entry("har", D[1], D[0], 0.0, 0, "skipped", "late")
    L.record_entry("always_short", D[1], D[0], 1.0, 0, "skipped", "late")
    L.record_entry("har", D[2], D[1], 0.0, 0, "skipped", "missed")
    tid = L.add_tranche("always_short", D[0], D[1], FLY, 10, 16.5, 16.4, "o")
    L.close_tranche(tid, D[3], 10.0, "x")
    L._db.execute("UPDATE tranches SET exit_debit=NULL, status='assigned'"); L._db.commit()
    L.start_run(D[1], "r"); L.finish_run(D[1], "done")
    L.start_run(D[2], "r"); L.finish_run(D[2], "error")
    bars = fly_bars([20, 16.5, 13, 12])
    bars["SPY"] = s([600, 601, 602, 603])
    spx = pd.Series(4000.0, index=pd.bdate_range("2026-11-25", periods=20)) * np.exp(np.arange(20) * 0.001)
    r = build_report(L, _broker_with(bars, D), spx, pd.Series(18.0, index=spx.index), D[3])
    c = r["counts"]
    assert c["late"] == 2 and c["missed"] == 1 and c["unfilled"] == 0
    assert c["assignments"] == 1 and c["unknown_exit_price"] == 1
    assert c["runs_done"] == 1 and c["runs_error"] == 1
    assert r["assignment_pnl_approximate"] is True
    assert r["books"]["always_short"]["mean_contracts"] == 10.0  # 10 contracts / 1 entry row
    assert r["slippage"]["always_short"] == pytest.approx(0.1) and r["slippage"]["approximate"] is True
    assert r["checkpoint"]["note"] and r["har_minus_as_ci"]["n_days"] == 3
    assert r["fidelity"]["daily_corr"] != r["fidelity"]["daily_corr"]  # NaN: no shadow rows
    assert r["checkpoint"]["mechanics_ok"] is False
    assert r["checkpoint"]["run_frac"] == pytest.approx(0.5)  # asof D[3] has no run row: sessions D[1], D[2]
    assert r["first_trade_date"] == D[1].isoformat() and r["counts"]["expired"] == 0


def test_n_sessions_includes_asof_once_it_has_a_run_row(L):
    L.add_tranche("always_short", D[0], D[1], FLY, 10, 16.5, 16.4, "o")
    L.start_run(D[1], "r"); L.finish_run(D[1], "done")
    L.start_run(D[3], "r"); L.finish_run(D[3], "done")
    bars = fly_bars([20, 16.5, 13, 12])
    bars["SPY"] = s([600, 601, 602, 603])
    spx = pd.Series(4000.0, index=pd.bdate_range("2026-11-25", periods=20))
    r = build_report(L, _broker_with(bars, D), spx, pd.Series(18.0, index=spx.index), D[3])
    assert r["checkpoint"]["run_frac"] == pytest.approx(2 / 3)  # sessions D[1]..D[3]


def test_exposure_matched_scale_is_realized_har_over_realized_as(L):
    L.record_entry("always_short", D[1], D[0], 1.0, 8, "filled")
    L.record_entry("always_short", D[2], D[0], 1.0, 6, "filled")
    L.record_entry("har", D[1], D[0], 1.0, 28, "filled")
    L.record_entry("har", D[2], D[0], 0.0, 0, "zero", "zero_contracts")
    L.add_tranche("always_short", D[0], D[1], FLY, 8, 16.5, 16.4, "a1")
    L.add_tranche("always_short", D[0], D[2], FLY, 6, 16.5, 16.4, "a2")
    L.add_tranche("har", D[0], D[1], FLY, 28, 16.5, 16.4, "h1")
    bars = fly_bars([20, 16.5, 13, 12])
    bars["SPY"] = s([600, 601, 602, 603])
    spx = pd.Series(4000.0, index=pd.bdate_range("2026-11-25", periods=20))
    r = build_report(L, _broker_with(bars, D), spx, pd.Series(18.0, index=spx.index), D[3])
    assert r["books"]["always_short"]["mean_contracts"] == 7.0 and r["books"]["har"]["mean_contracts"] == 14.0
    assert r["exposure_matched_as"]["scale"] == pytest.approx(2.0)  # 14 / 7, not 14 / AS_BASE(10)


def test_build_report_end_to_end_with_shadow_rows(L):
    bars, spy, call, put, expiry, K, idx = _straddle_world(L)
    for i in (1, 2):  # more shadow entries on later days (same contracts are fine for the formula)
        L.add_shadow(idx[i].date(), idx[i - 1].date(), "CALL", "PUT", K, expiry.date(), 1, 1, 1, 1, spy.iloc[i])
    L.add_tranche("always_short", date(2026, 11, 30), idx[0].date(), FLY, 5, 16.5, 16.4, "o")
    L.record_entry("always_short", idx[0].date(), date(2026, 11, 30), 1.0, 5, "filled")
    L.start_run(idx[0].date(), "r"); L.finish_run(idx[0].date(), "done")
    bars.update({s_: pd.Series(np.linspace(v, v - 2, len(idx)), index=idx) for s_, v in
                 (("SC", 10.0), ("SP", 9.0), ("LC", 2.0), ("LP", 2.0))})
    spx = pd.Series(4000 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, .01, 40))),
                    index=pd.bdate_range("2026-11-25", periods=40))
    vix = pd.Series(18.0 + np.random.default_rng(2).normal(0, 1, 40), index=spx.index)
    days = [d.date() for d in idx]
    r = build_report(L, _broker_with(bars, days), spx, vix, days[-1])
    f = r["fidelity"]
    assert r["counts"]["shadow_used"] == 3 and r["counts"]["shadow_skipped"] == 0
    assert f["n_days"] > 3 and np.isfinite(f["daily_corr"]) and np.isfinite(f["beta"])
    assert np.isfinite(f["fly_vs_shadow_corr"]) and np.isfinite(f["fly_vs_proxy_corr"])
    assert r["checkpoint"]["daily_corr"] == f["daily_corr"]
    assert r["first_trade_date"] == idx[0].date().isoformat()
    assert r["books"]["always_short"]["total"] != 0.0 and r["exposure_matched_as"]["scale"] == 0.0


def test_expired_tranche_is_marked_to_expiry_not_forever(L):
    f = Fly(D[2], 600.0, 610.0, 590.0, "SC", "SP", "LC", "LP")
    tid = L.add_tranche("har", D[0], D[0], f, 1, 16.5, 16.4, "o")
    L.expire_tranche(tid)
    bars = fly_bars([20, 16.5, 13, 5])
    pnl = book_pnl(L, bars, s([600] * 4), "har")
    assert pnl.sum() == pytest.approx((16.5 - 13) * 100)  # stops at expiry D[2]; D[3] move excluded


def test_empty_ledger_report(L):
    r = build_report(L, _broker_with({}, []), pd.Series(dtype=float), pd.Series(dtype=float), D[3])
    assert r["books"]["har"]["total"] == 0.0 and r["har_minus_as_ci"] is None
    assert r["assignment_pnl_approximate"] is False
