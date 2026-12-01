"""Read-only forward-paper report: per-book P&L, fidelity vs the backtest proxy, checkpoint verdict.

Approximations (stated in the report): option legs are marked at daily bar closes (forward-filled
on days without a trade); hedge trades are assumed to occur at that day's close; assignment share
deliveries are priced at spot (Ruling M), so P&L around assignments is approximate.
"""

import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd

from volj.alpaca_check import hedged_short_straddle_pnl, ols_beta, proxy_agreement, vega_scale
from volj.config_fwd import (BOOKS, BOOT, COST_VOLPT, HOLD, MECH_MIN_CORR,
                             MECH_MIN_RUN_FRAC, SKIP_REASONS)
from volj.fwd.ledger import Ledger, Tranche
from volj.gate import block_bootstrap_ci
from volj.pnl import max_drawdown, sharpe, short_var_ladder_pnl

log = logging.getLogger(__name__)
NOTE = "6 months is underpowered; not proof"
_EMPTY = pd.Series(dtype=float)


def _ts(d) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


def _tranche_pnl(t: Tranche, bars: dict[str, pd.Series], spy: pd.Series) -> pd.Series:
    """Daily $ P&L of one short fly: value falls -> gain. Entry at fill credit, exit at fill debit."""
    e = _ts(t.entry_date)
    end = (_ts(t.exit_date) if t.exit_date is not None
           else _ts(t.expiry) if t.status == "expired" else spy.index[-1])
    window = spy.index[(spy.index >= e) & (spy.index <= end)]
    if len(window) == 0:
        return _EMPTY
    f = t.fly

    def leg(sym: str) -> pd.Series:
        b = bars.get(sym)
        if b is None:
            return pd.Series(np.nan, index=window)
        b = b.sort_index()
        return b.reindex(b.index.union(spy.index)).ffill().reindex(window)

    value = leg(f.short_call) + leg(f.short_put) - leg(f.long_call) - leg(f.long_put)
    if pd.isna(value.iloc[0]):
        value.iloc[0] = t.credit
    value = value.ffill()
    if t.exit_date is not None and t.exit_debit is not None and end in value.index:
        value.loc[end] = t.exit_debit
    prev = value.shift(1)
    prev.iloc[0] = t.credit
    return (prev - value) * t.contracts * 100


def book_pnl(ledger: Ledger, bars: dict[str, pd.Series], spy: pd.Series, book: str) -> pd.Series:
    """Daily $ P&L of a book from the first ledger entry (any book) to the last SPY bar."""
    spy = spy.sort_index()
    all_t = ledger.all_tranches()
    hed = ledger.hedges()
    firsts = [_ts(t.entry_date) for t in all_t] + ([hed["date"].min()] if len(hed) else [])
    if not firsts:
        return _EMPTY
    idx = spy.index[spy.index >= min(firsts)]
    pnl = pd.Series(0.0, index=idx)
    for t in ledger.all_tranches(book):
        pnl = pnl.add(_tranche_pnl(t, bars, spy), fill_value=0.0)
    h = ledger.hedges(book)
    if len(h):
        trades = h.groupby("date")["shares"].sum().reindex(spy.index, fill_value=0)
        prior = trades.cumsum().shift(1, fill_value=0)  # shares held into each day
        pnl = pnl.add((prior * spy.diff().fillna(0.0)).reindex(idx), fill_value=0.0)
    return pnl.reindex(idx).fillna(0.0)


def _shadow(ledger: Ledger, bars: dict[str, pd.Series], spy: pd.Series):
    """(pnl, used signal dates, n_skipped): variance-unit shadow straddle ladder, weight 1."""
    spy = spy.sort_index()
    pnl = pd.Series(0.0, index=spy.index)
    used: list[pd.Timestamp] = []
    skipped = 0
    for r in ledger.shadow_rows().itertuples():
        e = r.entry_date
        try:
            call, put = bars[r.call_symbol], bars[r.put_symbol]
            p = hedged_short_straddle_pnl(call, put, spy.loc[e:], r.strike, r.expiry, hold=HOLD)
            scale = vega_scale(spy[e], r.strike, (r.expiry - e).days / 365.0, call[e] + put[e])
        except (KeyError, ValueError) as err:
            log.warning("shadow entry %s skipped: %s", e.date(), err)
            skipped += 1
            continue
        pnl = pnl.add(p * scale / HOLD, fill_value=0.0)
        used.append(r.signal_date)
    return pnl, used, skipped


def shadow_straddle_pnl(ledger: Ledger, bars: dict[str, pd.Series], spy: pd.Series) -> pd.Series:
    return _shadow(ledger, bars, spy)[0]


def proxy_pnl(ledger: Ledger, spx: pd.Series, vix: pd.Series, signal_dates=None) -> pd.Series:
    """Backtest proxy with weight 1 on the shadow rows' signal dates (or the given subset)."""
    sig = ledger.shadow_rows()["signal_date"] if signal_dates is None else signal_dates
    w = pd.Series(0.0, index=spx.index)
    w[w.index.isin([_ts(s) for s in sig])] = 1.0
    return short_var_ladder_pnl(w, spx, vix, COST_VOLPT, HOLD)


def _stats(pnl: pd.Series) -> dict:
    return {"sharpe": sharpe(pnl) if len(pnl) else 0.0,
            "max_dd": max_drawdown(pnl) if len(pnl) else 0.0,
            "total": float(pnl.sum())}


def _mean_contracts(ledger: Ledger, book: str) -> float:
    n_days = len(ledger.entries(book))
    return sum(t.contracts for t in ledger.all_tranches(book)) / n_days if n_days else 0.0


def _corr(a: pd.Series, b: pd.Series) -> float:
    live = (a != 0) | (b != 0)
    return proxy_agreement(a[live], b[live])["daily_corr"] if live.any() else float("nan")


def checkpoint_verdict(report: dict, n_sessions: int, n_runs_done: int) -> dict:
    run_frac = n_runs_done / n_sessions if n_sessions else 0.0
    corr = report["fidelity"]["daily_corr"]
    mechanics = bool(run_frac >= MECH_MIN_RUN_FRAC and corr >= MECH_MIN_CORR)  # NaN corr -> False
    har, a_s = report["books"]["har"], report["books"]["always_short"]
    keep = bool(har["sharpe"] >= a_s["sharpe"] and har["max_dd"] <= report["exposure_matched_as"]["max_dd"])
    return {"mechanics_ok": mechanics, "keep_watching": keep, "run_frac": run_frac,
            "daily_corr": corr, "note": NOTE}


def build_report(ledger: Ledger, broker, spx: pd.Series, vix: pd.Series, asof: date) -> dict:
    tr = ledger.all_tranches()
    shadow = ledger.shadow_rows()
    firsts = [t.entry_date for t in tr] + [d.date() for d in shadow["entry_date"]]
    start = min(firsts) if firsts else asof
    syms = {"SPY"} | {s for t in tr for s in t.fly.symbols()} | set(shadow["call_symbol"]) | set(shadow["put_symbol"])
    bars = broker.daily_bars(sorted(syms), start, asof)
    spy = bars.get("SPY", _EMPTY).sort_index()

    pnls = {b: book_pnl(ledger, bars, spy, b) for b in BOOKS} if len(spy) else {b: _EMPTY for b in BOOKS}
    books = {b: {**_stats(pnls[b]), "mean_contracts": _mean_contracts(ledger, b)} for b in BOOKS}

    a_s, har = pnls["always_short"], pnls["har"]
    both = pd.concat([har, a_s], axis=1, join="inner").dropna()
    ci = None
    if len(both):
        d = (both.iloc[:, 0] - both.iloc[:, 1]).to_numpy()
        lo, hi = block_bootstrap_ci(d, block=BOOT[0], n_boot=BOOT[1], alpha=BOOT[3], seed=BOOT[2])
        ci = {"mean": float(d.mean()), "lo": lo, "hi": hi, "n_days": len(d)}
    # Ruling T: HAR realized mean contracts / always-short realized mean contracts (not nominal AS_BASE)
    as_mean = books["always_short"]["mean_contracts"]
    scale = books["har"]["mean_contracts"] / as_mean if as_mean else 0.0
    exposure_matched = {**_stats(a_s * scale), "scale": scale}

    shadow_pnl, used, n_skipped = _shadow(ledger, bars, spy) if len(spy) else (_EMPTY, [], len(shadow))
    proxy = proxy_pnl(ledger, spx, vix, used) if used else _EMPTY
    live = (shadow_pnl != 0) | (proxy.reindex(shadow_pnl.index).fillna(0.0) != 0)
    real, prox = shadow_pnl[live], proxy.reindex(shadow_pnl.index).fillna(0.0)[live]
    fidelity = proxy_agreement(real, prox) if len(real) else {
        "daily_corr": float("nan"), "cum_sign_agree": False, "n_days": 0}
    fidelity["beta"] = ols_beta(real, prox) if len(real) > 2 and prox.var() > 0 else float("nan")
    fidelity["fly_vs_shadow_corr"] = _corr(a_s, shadow_pnl) if len(a_s) else float("nan")
    fidelity["fly_vs_proxy_corr"] = _corr(a_s, prox.reindex(a_s.index).fillna(0.0)) if len(a_s) else float("nan")
    fidelity["gated"] = "shadow_vs_proxy only; fly correlations reported, not gated"

    slip = {b: (float(np.mean([t.credit - t.mid_at_submit for t in ledger.all_tranches(b)]))
                if ledger.all_tranches(b) else None) for b in BOOKS}
    slip["approximate"] = True  # mid_at_submit is from the submit-time quote, not the true mid at fill

    ent = ledger.entries()
    runs = ledger.runs()
    n_done = int((runs["status"] == "done").sum()) if len(runs) else 0
    counts = {r: int((ent["reason"] == r).sum()) if len(ent) else 0 for r in SKIP_REASONS}
    counts.update({
        "assignments": sum(t.status == "assigned" for t in tr),
        "expired": sum(t.status == "expired" for t in tr),
        "runs_done": n_done,
        "runs_error": int((runs["status"] == "error").sum()) if len(runs) else 0,
        "unknown_exit_price": sum(t.exit_date is not None and t.exit_debit is None for t in tr),
        "shadow_used": len(used), "shadow_skipped": n_skipped})

    first_run = runs["date"].min().date() if len(runs) else start
    ran_asof = bool(len(runs)) and bool((runs["date"].dt.date == asof).any())
    n_sessions = len(broker.sessions(first_run, asof if ran_asof else asof - timedelta(days=1)))
    report = {
        "asof": asof.isoformat(),
        "first_trade_date": min(t.entry_date for t in tr).isoformat() if tr else None,
        "books": books, "har_minus_as_ci": ci,
        "exposure_matched_as": exposure_matched, "fidelity": fidelity, "slippage": slip,
        "counts": counts,
        "assignment_pnl_approximate": any(t.status == "assigned" for t in tr),
        "approximations": ["legs marked at daily bar closes (forward-filled)",
                           "hedge trades assumed at that day's close",
                           "assignment share deliveries priced at spot (Ruling M)"]}
    report["checkpoint"] = checkpoint_verdict(report, n_sessions, n_done)
    return report
