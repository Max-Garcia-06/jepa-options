import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.fwd_fakes import FakeBroker
from tests.test_fwd_run import mk_broker, mk_inputs
from volj import r02
from volj import config_r02 as c
from volj.fwd.signal import freeze_har_model, har_weight, har_weights, r02_ctx

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fwd = _load("fwd")
launchd = _load("fwd_launchd")


def freeze(tmp_path):
    fwd.main(["--stage", "freeze", "--smoke", "--out", str(tmp_path)])


def test_har_weights_equals_per_date():
    ctx = r02_ctx(smoke=True)
    m = freeze_har_model(ctx)
    at = ctx.splits["test"]
    want = pd.Series([har_weight(m, ctx.spx, ctx.vix, t) for t in at], index=at)
    pd.testing.assert_series_equal(har_weights(m, ctx.spx, ctx.vix, at), want, atol=1e-12, rtol=0,
                                   check_freq=False)


def test_freeze_smoke_writes_model_and_freeze(tmp_path):
    freeze(tmp_path)
    fz = json.loads((tmp_path / "freeze.json").read_text())
    assert set(fz) == {"git_rev", "dirty", "config_fwd_sha256", "har_model_sha256", "raw_sha256",
                       "frozen_at"}
    assert fz["config_fwd_sha256"] == fwd.config_fwd_sha256()
    assert fz["har_model_sha256"] == fwd.sha256_file(tmp_path / "har_model.json")
    ctx = r02_ctx(smoke=True)
    assert (tmp_path / "har_model.json").read_text() == freeze_har_model(ctx).to_json()


def test_freeze_refuses_existing(tmp_path):
    freeze(tmp_path)
    with pytest.raises(RuntimeError, match="already exists"):
        freeze(tmp_path)


def test_freeze_refuses_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(fwd, "har_weights", lambda m, s, v, at: pd.Series(1e3, index=at))
    with pytest.raises(RuntimeError, match="reproduce"):
        freeze(tmp_path)
    assert not (tmp_path / "freeze.json").exists()


def test_run_refuses_without_freeze(tmp_path):
    with pytest.raises(RuntimeError, match="freeze"):
        fwd.main(["--stage", "run", "--out", str(tmp_path)])


def test_run_refuses_changed_config_sha(tmp_path, monkeypatch):
    freeze(tmp_path)
    monkeypatch.setattr(fwd, "config_fwd_sha256", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="config_fwd"):
        fwd.main(["--stage", "run", "--out", str(tmp_path)])


def test_run_refuses_changed_model(tmp_path):
    freeze(tmp_path)
    (tmp_path / "har_model.json").write_text("{}")
    with pytest.raises(RuntimeError, match="har_model"):
        fwd.main(["--stage", "run", "--out", str(tmp_path)])


def test_run_dry_run_uses_fake_broker(tmp_path, monkeypatch):
    freeze(tmp_path)
    b = mk_broker()
    monkeypatch.setattr(fwd, "make_broker", lambda: b)
    monkeypatch.setattr(fwd, "load_live_inputs", lambda d: mk_inputs()())
    monkeypatch.setattr(fwd, "notify_mac", lambda m: None)
    fwd.main(["--stage", "run", "--out", str(tmp_path), "--dry-run"])
    assert b.submitted == []
    js = json.loads((tmp_path / "runs" / "2026-12-01.json").read_text())
    assert js["status"] == "dry_run"


def test_report_stage_writes_files(tmp_path, monkeypatch):
    b = mk_broker()
    monkeypatch.setattr(fwd, "make_broker", lambda: b)
    monkeypatch.setattr(fwd, "load_live_inputs", lambda d: mk_inputs()())
    fwd.main(["--stage", "report", "--out", str(tmp_path)])
    assert (tmp_path / "report.json").exists() and (tmp_path / "report.md").exists()


def test_launchd_print_renders_plist():
    out = launchd.render_plist(uv="/x/uv", repo=Path("/r"))
    assert "<integer>12</integer>" in out and "<integer>40</integer>" in out
    assert "com.jepaoptions.fwd" in out and "/x/uv" in out and "scripts/fwd.py" in out
    assert out.count("<key>Weekday</key>") == 5
    assert "/r/outputs/fwd/launchd.log" in out
