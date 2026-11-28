"""Round 2: frozen R1 strategy, one-shot test look.

uv run scripts/run_r02.py --stage {freeze,test,alpaca} [--out outputs/r02]
                          [--r01-dir outputs/r01/core] [--data-dir data/raw] [--smoke]

Order is the point: freeze touches train/val only; `test` runs every check before the lock is
taken, and nothing is computed on test-period data until test_look.lock exists.
"""

import argparse
import hashlib
import json
import logging
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from volj import alpaca_check, r02
from volj import config_r02 as c
from volj.config import H
from volj.controls import har_regressors
from volj.data.fetch import CBOE_SYMS, load_raw
from volj.gate import REPO_ROOT, acquire_test_lock, git_dirty, git_rev, write_report
from volj.pipeline import (_restrict, hash_inputs, prelock_checks, prepare, require_clean_tree,
                           synthetic_raw, truncate_raw)
from volj.pnl import sharpe
from volj.splits import test_end
from volj.strategies import s1_weights

log = logging.getLogger("run_r02")
REAL_RAW_KEYS = [f"raw/{s}.csv" for s in CBOE_SYMS] + ["raw/SPX.parquet"]


def config_r02_sha256() -> str:
    return hashlib.sha256((REPO_ROOT / "volj" / "config_r02.py").read_bytes()).hexdigest()


def _data_dir(args) -> Path:
    return args.data_dir or REPO_ROOT / "data" / "raw"


def _r01_meta(args) -> dict:
    return json.loads((args.r01_dir / "val_gate.json").read_text())["meta"]


def _raw_keys(recorded: dict, smoke: bool) -> list:
    keys = [k for k in recorded if k.startswith("raw/")]
    if not smoke and sorted(keys) != sorted(REAL_RAW_KEYS):
        raise RuntimeError(f"recorded raw input hashes {sorted(keys)} != expected {sorted(REAL_RAW_KEYS)}")
    return keys


def _check_hashes(recorded: dict, args, what: str) -> dict:
    keys = _raw_keys(recorded, args.smoke)
    now = hash_inputs(keys, _data_dir(args), args.out)
    bad = [k for k in keys if now[k] != recorded[k]]
    if bad:
        raise RuntimeError(f"raw inputs differ from {what}: {bad}")
    return {k: now[k] for k in keys}


def _build_ctx(args, m: dict):
    """Context truncated at the recorded data end. Panel/scaler/VRP only; no test P&L."""
    data_end = m["data_end"]
    if not args.smoke:
        if (m["data_end"], m["test_end"]) != (c.DATA_END, c.TEST_END):
            raise RuntimeError(f"r01 data_end/test_end {m['data_end']}/{m['test_end']} != "
                               f"{c.DATA_END}/{c.TEST_END}")
    raw = synthetic_raw() if args.smoke else load_raw(_data_dir(args), CBOE_SYMS)
    ctx = prepare(truncate_raw(raw, data_end), c.R1_FEATURE_SET, c.R1_COST, seeds=(0,),
                  epochs=0, min_seeds=1)
    if not args.smoke and str(test_end(ctx.dates).date()) != c.TEST_END:
        raise RuntimeError(f"test_end {test_end(ctx.dates).date()} != {c.TEST_END}")
    return ctx


def _check_r01_meta(m: dict, args) -> None:
    """Non-smoke: round 1 must be a clean, real core run at the frozen cost."""
    if args.smoke:
        return
    for key, want in (("smoke", False), ("feature_set", c.R1_FEATURE_SET), ("cost", c.R1_COST),
                      ("dirty", False)):
        if m.get(key) != want:
            raise RuntimeError(f"r01 meta {key} is {m.get(key)!r}, expected {want!r}")


def _alpha(args) -> float:
    """Frozen alpha; smoke round 1 tunes it, so smoke follows the r01 smoke params."""
    if not args.smoke:
        return c.R1_RIDGE_ALPHA
    return float(json.loads((args.r01_dir / "params.json").read_text())["probe"]["lastday"]["ridge"])


def _val_replication(ctx, args) -> dict:
    tr, va = ctx.splits[c.R1_STD_SPLIT], ctx.splits["val"]
    w = s1_weights(r02.r1_predict(ctx, tr, va, _alpha(args)), r02._train_std(ctx))
    p = _restrict(ctx, w, c.R1_COST, *ctx.bounds("val"))
    ref = pd.read_parquet(args.r01_dir / "val_pnl.parquet")["S1__lastday"]
    if not p.index.equals(ref.index):
        raise RuntimeError("R1 val P&L index differs from round 1's S1__lastday")
    diff = float(np.max(np.abs(p.to_numpy() - ref.to_numpy())))
    if not np.allclose(p.to_numpy(), ref.to_numpy(), atol=1e-10, rtol=0):
        raise RuntimeError(f"R1 refit does not reproduce round-1 val P&L (max abs diff {diff:.3g})")
    return {"max_abs_diff": diff, "sharpe": sharpe(p)}


def stage_freeze(args) -> None:
    out = args.out
    if (out / "freeze.json").exists():
        raise RuntimeError(f"{out / 'freeze.json'} already exists; freeze is never re-run")
    if not args.smoke:
        require_clean_tree()
    if c.R1_INPUT != "lastday":
        raise RuntimeError(f"R1_INPUT {c.R1_INPUT!r} is not implemented (only 'lastday')")
    m = _r01_meta(args)
    _check_r01_meta(m, args)
    hashes = _check_hashes(m.get("input_sha256") or {}, args, "round-1 val run")
    ctx = _build_ctx(args, m)
    sanity = _val_replication(ctx, args)
    out.mkdir(parents=True, exist_ok=True)
    (out / "freeze.json").write_text(json.dumps({
        "raw_sha256": hashes, "data_end": m["data_end"], "test_end": m["test_end"],
        "git_rev": git_rev(), "dirty": git_dirty(), "config_r02_sha256": config_r02_sha256(),
        "r01_dir": str(args.r01_dir), "val_sanity": sanity}, indent=2))
    print({"val_sanity": sanity})


def _preflight(args):
    """Everything that can refuse, before the lock. Returns (ctx, meta)."""
    out = args.out
    if not (out / "freeze.json").exists():
        raise RuntimeError(f"{out / 'freeze.json'} missing; run --stage freeze first")
    fz = json.loads((out / "freeze.json").read_text())
    if not args.smoke:
        require_clean_tree()
    if fz["config_r02_sha256"] != config_r02_sha256():
        raise RuntimeError("config_r02.py differs from the frozen version")
    if fz["git_rev"] != git_rev():
        raise RuntimeError(f"git rev {git_rev()} != frozen {fz['git_rev']}")
    _check_hashes(fz["raw_sha256"], args, "freeze.json")
    ctx = _build_ctx(args, fz)
    prelock_checks(ctx, fz["data_end"], c.R1_STRESS)
    fit, t = r02.fit_dates(ctx, c.R1_FIT_SPLITS), ctx.splits["test"]
    r02.comparator_weights(ctx, fit, fit[-5:])  # exact post-lock fit set, at inside fit: no test dates
    r02.r1_weights(ctx, fit, fit[-5:])
    idx = ctx.spx.index  # date arithmetic only
    if (idx.get_indexer(t) < 0).any() or idx.get_loc(fit[-1]) + H + 1 >= idx.get_loc(t[0]):
        raise RuntimeError("HAR fit (train∪val) would overlap test dates")
    if har_regressors(ctx.spx).loc[t].isna().any().any():
        raise RuntimeError("NaN HAR regressors on test dates")
    return ctx, fz


def _run_test(args, ctx, fz) -> None:
    out = args.out
    fit, at = r02.fit_dates(ctx, c.R1_FIT_SPLITS), ctx.splits["test"]
    weights = {"R1": r02.r1_weights(ctx, fit, at), **r02.comparator_weights(ctx, fit, at)}
    lo, hi = ctx.bounds("test")
    base = r02.pnls(ctx, weights, c.R1_COST, lo, hi)
    sens = r02.pnls(ctx, weights, c.R1_COST_SENS, lo, hi)
    pd.DataFrame(weights).to_parquet(out / "test_weights.parquet")  # before any gate
    pd.DataFrame(base).to_parquet(out / "test_pnl.parquet")
    pd.DataFrame(sens).to_parquet(out / "test_pnl_sens.parquet")
    res = r02.evaluate(base, weights, c.R1_STRESS)
    res["cost_sensitivity"] = {"cost": c.R1_COST_SENS, "report_only": True,
                               **r02.evaluate(sens, weights, c.R1_STRESS)}
    res["meta"] = {"git_rev": git_rev(), "dirty": git_dirty(), "smoke": args.smoke,
                   "config_r02_sha256": config_r02_sha256(), "freeze": fz,
                   "cost": c.R1_COST, "test_window": [str(lo.date()), str(hi.date())]}
    write_report(res, out / "test_gate.json")
    print({"pass": res["pass"], "g2": res["g2"]["strategy_pass"], "g3": res["g3"]["pass"]})


def stage_test(args) -> None:
    ctx, fz = _preflight(args)
    acquire_test_lock(args.out, precondition=args.out / "freeze.json")
    try:
        _run_test(args, ctx, fz)
    except Exception:
        (args.out / "test_failed.json").write_text(json.dumps(
            {"timestamp": datetime.now(timezone.utc).isoformat(),
             "traceback": traceback.format_exc()}, indent=2))
        raise


def stage_alpaca(args) -> None:
    out = args.out
    if not (out / "test_look.lock").exists():
        raise RuntimeError(f"{out / 'test_look.lock'} missing; alpaca check needs the test look")
    try:
        try:
            _check_hashes(json.loads((out / "freeze.json").read_text())["raw_sha256"], args, "freeze.json")
        except RuntimeError:
            (out / "alpaca_check.json").write_text(json.dumps(
                {"status": "skipped", "reason": "raw cache changed since freeze"}))
            return
        alpaca_check.main(["--weights-file", str(out / "test_weights.parquet"),
                           "--lock-dir", str(out), "--out", str(out / "alpaca_check.json")])
    except Exception as e:  # network/credential failures must never touch the gate files
        (out / "alpaca_check.json").write_text(json.dumps({"status": "skipped", "reason": str(e)}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["freeze", "test", "alpaca"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--r01-dir", type=Path, default=REPO_ROOT / c.R01_DIR)
    ap.add_argument("--data-dir", type=Path, default=None, help="raw data cache (default data/raw)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out = args.out or (Path(tempfile.mkdtemp(prefix="r02_smoke_")) if args.smoke
                            else REPO_ROOT / "outputs" / "r02")
    if not args.smoke and args.out.resolve() != (REPO_ROOT / "outputs" / "r02").resolve():
        raise RuntimeError(f"non-smoke runs spend the one-shot test set; --out must be "
                           f"{REPO_ROOT / 'outputs' / 'r02'}, got {args.out}")
    if args.smoke and args.out.resolve().is_relative_to(REPO_ROOT / "outputs" / "r02"):
        ap.error("--smoke must not write under outputs/r02; use a separate --out")
    {"freeze": stage_freeze, "test": stage_test, "alpaca": stage_alpaca}[args.stage](args)


if __name__ == "__main__":
    main()
