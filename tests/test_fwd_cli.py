import importlib.util
import json
import subprocess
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
    assert set(fz) == {"git_rev", "dirty", "smoke", "config_fwd_sha256", "signal_sha256", "contracts_sha256",
                       "har_model_sha256", "raw_sha256", "frozen_at"}
    assert fz["smoke"] is True
    assert fz["config_fwd_sha256"] == fwd.sha256_file(ROOT / "volj" / "config_fwd.py")
    assert fz["signal_sha256"] == fwd.sha256_file(ROOT / "volj" / "fwd" / "signal.py")
    assert fz["contracts_sha256"] == fwd.sha256_file(ROOT / "volj" / "fwd" / "contracts.py")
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


@pytest.fixture
def notes(monkeypatch):
    got: list[str] = []
    monkeypatch.setattr(fwd, "notify_mac", got.append)
    return got


def run_args(tmp_path, *extra):
    return ["--stage", "run", "--out", str(tmp_path), "--smoke", *extra]


def test_run_refuses_without_freeze(tmp_path, notes):
    with pytest.raises(RuntimeError, match="freeze"):
        fwd.main(run_args(tmp_path))


@pytest.mark.parametrize("key,name", [("config_fwd_sha256", "config_fwd"), ("signal_sha256", "signal"),
                                      ("contracts_sha256", "contracts")])
def test_run_refuses_changed_pinned_code(tmp_path, monkeypatch, notes, key, name):
    freeze(tmp_path)
    real = fwd.code_sha256
    monkeypatch.setattr(fwd, "code_sha256", lambda rel: "0" * 64 if fwd.PINNED[key] == rel else real(rel))
    with pytest.raises(RuntimeError, match=name):
        fwd.main(run_args(tmp_path))


def test_run_refuses_changed_model(tmp_path, notes):
    freeze(tmp_path)
    (tmp_path / "har_model.json").write_text("{}")
    with pytest.raises(RuntimeError, match="har_model"):
        fwd.main(run_args(tmp_path))


def test_real_run_refuses_a_smoke_freeze(tmp_path, notes):
    freeze(tmp_path)
    with pytest.raises(RuntimeError, match="smoke"):
        fwd.main(["--stage", "run", "--out", str(tmp_path)])


def failure_records(tmp_path):
    return [json.loads(p.read_text()) for p in (tmp_path / "runs").glob("*.json")]


def test_refusal_is_notified_and_written_to_the_days_record(tmp_path, notes):
    with pytest.raises(RuntimeError, match="freeze"):
        fwd.main(run_args(tmp_path))
    assert len(notes) == 1 and "freeze" in notes[0]
    (rec,) = failure_records(tmp_path)
    assert rec["status"] == "error" and "freeze" in rec["error"]


def test_broker_construction_failure_is_notified_and_recorded(tmp_path, monkeypatch, notes):
    freeze(tmp_path)

    def no_keys():
        raise RuntimeError("missing .env keys")
    monkeypatch.setattr(fwd, "make_broker", no_keys)
    with pytest.raises(RuntimeError, match="missing .env"):
        fwd.main(run_args(tmp_path))
    assert len(notes) == 1 and "missing .env" in notes[0]
    assert "missing .env" in failure_records(tmp_path)[0]["error"]


def test_paper_guard_refusal_is_notified_and_recorded(tmp_path, monkeypatch, notes):
    freeze(tmp_path)
    b = mk_broker()
    b.set_account(1.0, 1.0, is_paper=False)
    monkeypatch.setattr(fwd, "make_broker", lambda: b)
    with pytest.raises(RuntimeError, match="not a paper account"):
        fwd.main(run_args(tmp_path))
    assert any("not a paper account" in n for n in notes)
    assert "not a paper account" in failure_records(tmp_path)[0]["error"]
    assert b.submitted == []


def test_error_inside_run_day_is_not_notified_twice(tmp_path, monkeypatch, notes):
    freeze(tmp_path)
    b = mk_broker()

    def boom():
        raise RuntimeError("spy down")
    b.spy_price = boom
    monkeypatch.setattr(fwd, "make_broker", lambda: b)
    monkeypatch.setattr(fwd, "load_live_inputs", lambda d: mk_inputs()())
    with pytest.raises(RuntimeError, match="spy down"):
        fwd.main(run_args(tmp_path))
    assert len(notes) == 1
    (rec,) = failure_records(tmp_path)
    assert rec["status"] == "error" and rec["events"]  # run_day's own full record, not overwritten


def test_too_early_and_late_are_notified(tmp_path, monkeypatch, notes):
    freeze(tmp_path)
    for hm, status in (((15, 34), "too_early"), ((15, 59), "late")):
        b = mk_broker(hm=hm)
        monkeypatch.setattr(fwd, "make_broker", lambda b=b: b)
        monkeypatch.setattr(fwd, "load_live_inputs", lambda d: mk_inputs()())
        fwd.main(run_args(tmp_path, "--dry-run"))
        assert status in notes[-1]


def test_run_dry_run_uses_fake_broker(tmp_path, monkeypatch):
    freeze(tmp_path)
    b = mk_broker()
    monkeypatch.setattr(fwd, "make_broker", lambda: b)
    monkeypatch.setattr(fwd, "load_live_inputs", lambda d: mk_inputs()())
    monkeypatch.setattr(fwd, "notify_mac", lambda m: None)
    fwd.main(["--stage", "run", "--out", str(tmp_path), "--dry-run", "--smoke"])
    assert b.submitted == []
    js = json.loads((tmp_path / "runs" / "2026-12-01.json").read_text())
    assert js["status"] == "dry_run"
    assert set(js["meta"]) == {"git_rev", "git_dirty", "run_py_sha256", "orders_py_sha256"}
    assert isinstance(js["meta"]["git_dirty"], bool)
    assert js["meta"]["run_py_sha256"] == fwd.sha256_file(ROOT / "volj" / "fwd" / "run.py")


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


def test_install_boots_out_before_bootstrap(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, check=False, **kw):
        calls.append((cmd[1], check))
        if cmd[1] == "bootout":
            raise subprocess.CalledProcessError(3, cmd)  # not loaded yet: must be ignored
        return None
    monkeypatch.setattr(launchd.subprocess, "run", fake_run)
    monkeypatch.setattr(launchd, "PLIST", tmp_path / "agent.plist")
    monkeypatch.setattr(launchd, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(launchd.shutil, "which", lambda name: "/bin/echo")
    launchd.main(["--install"])
    assert [c[0] for c in calls] == ["bootout", "bootstrap"] and calls[1][1] is True
    assert (tmp_path / "agent.plist").exists()
