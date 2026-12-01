"""Forward paper trading CLI.

uv run scripts/fwd.py --stage {freeze,run,report} [--out outputs/fwd] [--dry-run] [--smoke]
"""

import argparse
import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from volj import r02
from volj import config_r02 as c
from volj.alpaca_check import load_keys
from volj.data.fetch import CBOE_SYMS
from volj.fwd.broker import AlpacaBroker
from volj.fwd.ledger import Ledger
from volj.fwd.report import build_report
from volj.fwd.run import load_live_inputs, notify_mac, run_day
from volj.fwd.signal import HarModel, freeze_har_model, har_weights, r02_ctx
from volj.gate import REPO_ROOT, git_dirty, git_rev, write_report
from volj.pipeline import hash_inputs, require_clean_tree, sha256_file

log = logging.getLogger("fwd")
ET = ZoneInfo("America/New_York")
REAL_RAW_KEYS = [f"raw/{s}.csv" for s in CBOE_SYMS] + ["raw/SPX.parquet"]
R02_DIR = REPO_ROOT / "outputs" / "r02"


def make_broker():
    return AlpacaBroker(load_keys())


# Ruling S: the freeze pins the parameters and the rule code (expiry/strike rule, signal formula).
PINNED = {"config_fwd_sha256": "volj/config_fwd.py", "signal_sha256": "volj/fwd/signal.py",
          "contracts_sha256": "volj/fwd/contracts.py"}
# Operational code: not pinned (fixes stay possible) but its hash is logged in every run JSON.
LOGGED = {"run_py_sha256": "volj/fwd/run.py", "orders_py_sha256": "volj/fwd/orders.py"}


def code_sha256(rel: str) -> str:
    return sha256_file(REPO_ROOT / rel)


def run_meta() -> dict:
    return {"git_dirty": git_dirty(), **{k: code_sha256(rel) for k, rel in LOGGED.items()}}


def _reference(args, ctx) -> pd.Series:
    """The HAR weights the frozen model must reproduce."""
    if args.smoke:
        return r02.comparator_weights(ctx, r02.fit_dates(ctx, c.R1_FIT_SPLITS), ctx.splits["test"])["har"]
    return pd.read_parquet(R02_DIR / "test_weights.parquet")["har"]


def stage_freeze(args) -> None:
    out = args.out
    if (out / "freeze.json").exists():
        raise RuntimeError(f"{out / 'freeze.json'} already exists; freeze is never re-run")
    raw_sha = {}
    if not args.smoke:
        require_clean_tree()
        recorded = json.loads((R02_DIR / "freeze.json").read_text())["raw_sha256"]
        raw_sha = hash_inputs(REAL_RAW_KEYS, REPO_ROOT / "data" / "raw", R02_DIR)
        bad = [k for k in REAL_RAW_KEYS if raw_sha[k] != recorded.get(k)]
        if bad:
            raise RuntimeError(f"raw inputs differ from outputs/r02/freeze.json: {bad}")
    ctx = r02_ctx(smoke=args.smoke)
    model = freeze_har_model(ctx)
    want = _reference(args, ctx)
    got = har_weights(model, ctx.spx, ctx.vix, want.index)
    if not np.allclose(got.to_numpy(), want.to_numpy(), rtol=0, atol=1e-10):
        raise RuntimeError("frozen HAR model does not reproduce the round-2 har weights "
                           f"(max abs diff {np.max(np.abs(got.to_numpy() - want.to_numpy())):.3g})")
    out.mkdir(parents=True, exist_ok=True)
    (out / "har_model.json").write_text(model.to_json())
    (out / "freeze.json").write_text(json.dumps({
        "git_rev": git_rev(), "dirty": git_dirty(), "smoke": bool(args.smoke),
        **{k: code_sha256(rel) for k, rel in PINNED.items()},
        "har_model_sha256": sha256_file(out / "har_model.json"), "raw_sha256": raw_sha,
        "frozen_at": datetime.now(timezone.utc).isoformat()}, indent=2))
    print({"frozen": str(out), "n_reproduced": len(want)})


def stage_run(args) -> None:
    out = args.out
    if not (out / "freeze.json").exists():
        raise RuntimeError(f"{out / 'freeze.json'} missing; run --stage freeze first")
    fz = json.loads((out / "freeze.json").read_text())
    if fz.get("smoke") and not args.smoke:
        raise RuntimeError(f"{out / 'freeze.json'} is a --smoke freeze (synthetic data); refusing a real run")
    for key, rel in PINNED.items():
        if fz[key] != code_sha256(rel):
            raise RuntimeError(f"{Path(rel).name} differs from the frozen version")
    if fz["har_model_sha256"] != sha256_file(out / "har_model.json"):
        raise RuntimeError("har_model.json differs from the frozen version")
    model = HarModel.from_json((out / "har_model.json").read_text())
    ledger = Ledger(out / "ledger.sqlite")
    try:
        summary = run_day(make_broker(), ledger, model,
                          lambda: load_live_inputs(REPO_ROOT / "data" / "live"), out, git_rev(),
                          dry_run=args.dry_run, notify=notify_mac, meta=run_meta())
    finally:
        ledger.close()
    if summary["status"] in ("too_early", "late"):  # e.g. a Mac on the wrong timezone skips silently otherwise
        notify_mac(f"fwd run {summary['date']}: {summary['status']}, nothing traded")
    print({"status": summary["status"]})


def record_run_failure(out: Path, e: BaseException) -> None:
    """Any failure of the run stage (even before run_day) is notified and written to runs/<date>.json."""
    if getattr(e, "fwd_logged", False):  # run_day already notified and wrote its own record
        return
    notify_mac(f"fwd run failed: {e!r}")
    today = datetime.now(ET).date()
    p = Path(out) / "runs" / f"{today}.json"
    if p.exists():  # never clobber an earlier record of the day
        p = p.with_name(f"{today}-error-{datetime.now(ET):%H%M%S}.json")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"date": today.isoformat(), "status": "error", "stage": "run",
                                 "error": repr(e)}, indent=2))
    except Exception:
        log.exception("could not write the failure record")


def stage_report(args) -> None:
    out = args.out
    spx, vix = load_live_inputs(REPO_ROOT / "data" / "live")
    ledger = Ledger(out / "ledger.sqlite")
    try:
        rep = build_report(ledger, make_broker(), spx, vix, datetime.now(ET).date())
    finally:
        ledger.close()
    out.mkdir(parents=True, exist_ok=True)
    write_report(rep, out / "report.json")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["freeze", "run", "report"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out = args.out or (Path(tempfile.mkdtemp(prefix="fwd_smoke_")) if args.smoke
                            else REPO_ROOT / "outputs" / "fwd")
    stage = {"freeze": stage_freeze, "run": stage_run, "report": stage_report}[args.stage]
    if args.stage != "run":
        return stage(args)
    try:
        stage(args)
    except Exception as e:
        record_run_failure(args.out, e)
        raise


if __name__ == "__main__":
    main()
