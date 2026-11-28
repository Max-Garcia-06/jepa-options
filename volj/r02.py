"""Round 2: R1 (frozen round-1 last-day ridge VRP timing), its comparators, and evaluation."""

from collections.abc import Sequence

import pandas as pd

from volj.config_r02 import (R1_BOOT, R1_COMPARATORS, R1_DD_BENCH, R1_RIDGE_ALPHA,
                             R1_STD_SPLIT)
from volj.controls import har_vrp, lastday_control
from volj.gate import block_bootstrap_ci, g2, g3
from volj.pipeline import _restrict
from volj.pnl import max_drawdown, sharpe, window_loss
from volj.probes import fit_probe, predict
from volj.strategies import always_short, s1_weights, term_structure


def fit_dates(ctx, splits: Sequence[str]) -> pd.DatetimeIndex:
    """Sorted union of the named splits' dates."""
    idx = ctx.splits[splits[0]]
    for s in splits[1:]:
        idx = idx.union(ctx.splits[s])
    return pd.DatetimeIndex(idx).sort_values()


def r1_predict(ctx, fit: pd.DatetimeIndex, at: pd.DatetimeIndex,
               alpha: float = R1_RIDGE_ALPHA) -> pd.Series:
    est = fit_probe("ridge", lastday_control(ctx.scaled, fit), ctx.vrp.loc[fit], alpha)
    return predict("ridge", est, lastday_control(ctx.scaled, at))


def _train_std(ctx) -> float:
    return float(ctx.vrp.loc[ctx.splits[R1_STD_SPLIT]].std())


def r1_weights(ctx, fit: pd.DatetimeIndex, at: pd.DatetimeIndex) -> pd.Series:
    return s1_weights(r1_predict(ctx, fit, at), _train_std(ctx))


def comparator_weights(ctx, fit: pd.DatetimeIndex, at: pd.DatetimeIndex) -> dict:
    return {
        "always_short": always_short(at),
        "term_structure": term_structure(ctx.panel["vix"].loc[at], ctx.panel["vix6m"].loc[at]),
        "har": s1_weights(har_vrp(ctx.spx, ctx.vix, fit, at, ctx.cost), _train_std(ctx)),
    }


def pnls(ctx, weights: dict, cost: float, lo, hi) -> dict:
    return {k: _restrict(ctx, w, cost, lo, hi) for k, w in weights.items()}


def _yearly_sharpe(p: pd.Series) -> dict:
    return {int(y): sharpe(g) for y, g in p.groupby(p.index.year)}


def evaluate(pnl: dict, weights: dict, windows) -> dict:
    r1, bench = pnl["R1"], pnl[R1_DD_BENCH]
    comps = {k: pnl[k] for k in R1_COMPARATORS}
    gate2 = g2(r1, comps, bench, set(R1_COMPARATORS))
    gate3 = g3(r1, bench, windows)
    block, n_boot, seed, alpha = R1_BOOT
    lo, hi = block_bootstrap_ci(r1 - bench, block=block, n_boot=n_boot, alpha=alpha, seed=seed)
    w = weights["R1"]
    scale = float(w.mean())
    em = bench * scale
    report = {
        "boot_ci_vs_always_short": (lo, hi),
        "exposure_matched": {
            "scale": scale, "sharpe": sharpe(em), "max_dd": max_drawdown(em),
            "stress_losses": {f"{s}:{e}": window_loss(em, s, e) for s, e in windows}},
        "exposure": {"mean": scale, "median": float(w.median()),
                     "frac_zero": float((w == 0).mean())},
        "per_year_sharpe": {k: _yearly_sharpe(pnl[k]) for k in ("R1", *R1_COMPARATORS)},
    }
    return {"g2": gate2, "g3": gate3,
            "pass": bool(gate2["strategy_pass"] and gate3["pass"]), "report": report}
