import dataclasses

import numpy as np
import pandas as pd
import pytest

import volj.config_r02 as c
import volj.pipeline as pl
from volj import r02
from volj.controls import lastday_control
from volj.probes import fit_probe, predict
from volj.strategies import s1_weights


@pytest.fixture(scope="module")
def ctx():
    return pl.prepare(pl.synthetic_raw(), "core", 1.0, (0, 1), 1, 1)


def _fit_at(ctx):
    return r02.fit_dates(ctx, ("train",)), ctx.splits["val"]


def test_r1_weights_frozen_alpha(ctx):
    fit, at = _fit_at(ctx)
    est = fit_probe("ridge", lastday_control(ctx.scaled, fit), ctx.vrp.loc[fit], 1000.0)
    pred = predict("ridge", est, lastday_control(ctx.scaled, at))
    exp = s1_weights(pred, float(ctx.vrp.loc[ctx.splits["train"]].std()))
    pd.testing.assert_series_equal(r02.r1_weights(ctx, fit, at), exp, check_exact=True)


def test_r1_matches_round1_lastday_path(ctx):
    fit, at = _fit_at(ctx)
    params = {"probe": {"lastday": {"ridge": 1000.0}}}
    vrp = predict("ridge", fit_probe("ridge", lastday_control(ctx.scaled, fit),
                                     ctx.vrp.loc[fit], params["probe"]["lastday"]["ridge"]),
                  lastday_control(ctx.scaled, at))
    preds = {"vrp": {"jepa": vrp, "pca": vrp, "lastday": vrp}}
    out = pl.strategy_pnls(ctx, "S1", preds, params, at, "val", 1.0, fit)
    w = r02.r1_weights(ctx, fit, at)
    pd.testing.assert_series_equal(w, out["weights"]["lastday"], check_exact=True)
    lo, hi = ctx.bounds("val")
    pd.testing.assert_series_equal(r02.pnls(ctx, {"R1": w}, 1.0, lo, hi)["R1"],
                                   out["comparators"]["lastday"], check_exact=True)
    cw = r02.comparator_weights(ctx, fit, at)
    for k in c.R1_COMPARATORS:
        pd.testing.assert_series_equal(cw[k], out["weights"][k], check_exact=True)


def test_r1_uses_only_fit_dates(ctx):
    fit, at = _fit_at(ctx)
    base = r02.r1_predict(ctx, fit, at)
    ctx2 = dataclasses.replace(ctx, vrp=ctx.vrp.copy())
    other = ctx.vrp.index.difference(fit)
    ctx2.vrp.loc[other] += 100.0
    pd.testing.assert_series_equal(r02.r1_predict(ctx2, fit, at), base, check_exact=True)


def test_comparator_keys(ctx):
    fit, at = _fit_at(ctx)
    assert set(r02.comparator_weights(ctx, fit, at)) == {"always_short", "term_structure", "har"}


def _mk(n=300, seed=0):
    idx = pd.bdate_range("2022-01-03", periods=n)
    rng = np.random.default_rng(seed)
    return idx, rng


def _pnl(r1_mu, comp_mu, n=300):
    idx, rng = _mk(n)
    base = rng.normal(0, 1, n)
    mk = lambda mu: pd.Series(base * 0.1 + mu, index=idx)  # noqa: E731
    p = {"R1": mk(r1_mu), "always_short": mk(comp_mu), "term_structure": mk(comp_mu),
         "har": mk(comp_mu)}
    w = {"R1": pd.Series(0.5, index=idx)}
    return p, w, idx


def test_evaluate_pass_logic():
    win = [("2022-03-01", "2022-04-01")]
    p, w, _ = _pnl(0.05, 0.0)
    r = r02.evaluate(p, w, win)
    assert r["g2"]["strategy_pass"] and r["g3"]["pass"] and r["pass"] is True
    p["har"] = p["R1"] + 0.01  # one comparator now beats R1
    assert r02.evaluate(p, w, win)["pass"] is False
    p2, w2, _ = _pnl(0.0, 0.0)  # identical: tie -> not strictly better
    assert r02.evaluate(p2, w2, win)["pass"] is False


def test_exposure_matched_scaling():
    p, w, idx = _pnl(0.05, 0.0)
    w["R1"] = pd.Series(np.where(np.arange(len(idx)) % 2, 0.0, 1.0), index=idx)
    win = [("2022-03-01", "2022-04-01")]
    rep = r02.evaluate(p, w, win)["report"]
    s = float(w["R1"].mean())
    em = p["always_short"] * s
    assert rep["exposure_matched"]["scale"] == pytest.approx(0.5, abs=0.01)
    assert rep["exposure_matched"]["stress_losses"]["2022-03-01:2022-04-01"] == pytest.approx(
        float(-em.loc["2022-03-01":"2022-04-01"].sum()))
    assert rep["exposure"]["frac_zero"] == pytest.approx(0.5, abs=0.01)


def test_per_year_sharpe_keys():
    p, w, _ = _pnl(0.05, 0.0, n=600)
    rep = r02.evaluate(p, w, [("2022-03-01", "2022-04-01")])["report"]
    assert set(rep["per_year_sharpe"]) == {"R1", "always_short", "term_structure", "har"}
    assert {2022, 2023, 2024} <= set(rep["per_year_sharpe"]["R1"])
    assert len(rep["boot_ci_vs_always_short"]) == 2


def test_config_r02_r1_values():
    assert (c.R1_FEATURE_SET, c.R1_INPUT, c.R1_RIDGE_ALPHA) == ("core", "lastday", 1000.0)
    assert (c.R1_COST, c.R1_COST_SENS) == (1.0, 2.0)
    assert c.R1_FIT_SPLITS == ("train", "val") and c.R1_STD_SPLIT == "train"
    assert (c.DATA_END, c.TEST_END) == ("2026-11-20", "2026-10-21")
    assert c.R1_COMPARATORS == ("always_short", "term_structure", "har")
    assert c.R1_DD_BENCH == "always_short"
    assert c.R1_STRESS == [("2022-01-03", "2022-10-14"), ("2025-04-01", "2025-04-30")]
    assert c.R1_BOOT == (21, 2000, 12345, 0.05)
    assert c.R01_DIR == "outputs/r01/core"
