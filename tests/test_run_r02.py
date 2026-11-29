import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from volj import alpaca_check
from volj.gate import acquire_test_lock

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("run_r02", ROOT / "scripts" / "run_r02.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r02s = _load_script()


@pytest.fixture(scope="module")
def r01(tmp_path_factory):
    d = tmp_path_factory.mktemp("r01")
    for stage in ("pretrain", "val"):
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_round1.py"), "--stage",
                            stage, "--smoke", "--out", str(d)], cwd=ROOT, capture_output=True,
                           text=True, timeout=900)
        assert p.returncode == 0, p.stderr[-3000:]
    return d


@pytest.fixture
def env(r01, tmp_path):
    """Own r01 copy whose meta pins one fake raw file in a tmp data dir; fresh r02 out dir."""
    r = tmp_path / "r01"
    shutil.copytree(r01, r)
    data = tmp_path / "data"
    data.mkdir()
    (data / "VIX.csv").write_text("DATE,CLOSE\n01/02/2020,10\n")
    gate = json.loads((r / "val_gate.json").read_text())
    gate["meta"]["input_sha256"]["raw/VIX.csv"] = hashlib.sha256((data / "VIX.csv").read_bytes()).hexdigest()
    (r / "val_gate.json").write_text(json.dumps(gate))
    return {"r01": r, "data": data, "out": tmp_path / "r02"}


def run(env, stage):
    r02s.main(["--stage", stage, "--smoke", "--out", str(env["out"]), "--r01-dir", str(env["r01"]),
               "--data-dir", str(env["data"])])


def test_freeze_happy(env):
    run(env, "freeze")
    fz = json.loads((env["out"] / "freeze.json").read_text())
    assert fz["val_sanity"]["max_abs_diff"] <= 1e-10
    assert set(fz) >= {"raw_sha256", "data_end", "test_end", "git_rev", "dirty",
                       "config_r02_sha256", "r01_dir", "val_sanity"}
    assert list(fz["raw_sha256"]) == ["raw/VIX.csv"]


def test_freeze_refuses_hash_mismatch(env):
    (env["data"] / "VIX.csv").write_text("DATE,CLOSE\n01/02/2020,11\n")
    with pytest.raises(RuntimeError, match="raw inputs differ"):
        run(env, "freeze")
    assert not env["out"].exists()


def test_freeze_refuses_second_run(env):
    run(env, "freeze")
    before = (env["out"] / "freeze.json").read_text()
    with pytest.raises(RuntimeError, match="already exists"):
        run(env, "freeze")
    assert (env["out"] / "freeze.json").read_text() == before


def test_freeze_refuses_perturbed_val_pnl(env):
    p = env["r01"] / "val_pnl.parquet"
    df = pd.read_parquet(p)
    df["S1__lastday"] = df["S1__lastday"] + 1e-6
    df.to_parquet(p)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        run(env, "freeze")
    assert not (env["out"] / "freeze.json").exists()


def test_test_refuses_without_freeze(env):
    with pytest.raises(RuntimeError, match="freeze.json missing"):
        run(env, "test")
    assert not (env["out"] / "test_look.lock").exists()


def test_test_happy_and_one_shot(env):
    run(env, "freeze")
    run(env, "test")
    out = env["out"]
    assert (out / "test_look.lock").exists()
    res = json.loads((out / "test_gate.json").read_text())
    assert {"g2", "g3", "pass", "report", "cost_sensitivity", "meta"} <= set(res)
    assert res["cost_sensitivity"]["report_only"] is True
    w = pd.read_parquet(out / "test_weights.parquet")
    assert list(w.columns)[0] == "R1"
    assert set(w.columns) == {"R1", "always_short", "term_structure", "har"}
    assert (out / "test_gate.md").exists() and (out / "test_pnl.parquet").exists()
    before = (out / "test_gate.json").read_text()
    with pytest.raises(RuntimeError, match="test set already evaluated"):
        run(env, "test")
    assert (out / "test_gate.json").read_text() == before


def test_test_refuses_config_sha_mismatch(env, monkeypatch):
    run(env, "freeze")
    monkeypatch.setattr(r02s, "config_r02_sha256", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="config_r02.py differs"):
        run(env, "test")
    assert not (env["out"] / "test_look.lock").exists()


def test_test_refuses_raw_change_after_freeze(env):
    run(env, "freeze")
    (env["data"] / "VIX.csv").write_text("changed")
    with pytest.raises(RuntimeError, match="raw inputs differ"):
        run(env, "test")
    assert not (env["out"] / "test_look.lock").exists()


def test_post_lock_failure_writes_test_failed(env, monkeypatch):
    run(env, "freeze")
    monkeypatch.setattr(r02s.r02, "evaluate", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run(env, "test")
    assert (env["out"] / "test_failed.json").exists() and (env["out"] / "test_look.lock").exists()


def test_alpaca_requires_lock(env):
    env["out"].mkdir()
    with pytest.raises(RuntimeError, match="test_look.lock"):
        run(env, "alpaca")


def test_alpaca_failure_writes_skipped_and_leaves_gate(env, monkeypatch):
    run(env, "freeze")
    run(env, "test")
    out = env["out"]
    sha = hashlib.sha256((out / "test_gate.json").read_bytes()).hexdigest()

    def boom(argv):
        raise ConnectionError("no network")

    monkeypatch.setattr(alpaca_check, "main", boom)
    run(env, "alpaca")
    assert json.loads((out / "alpaca_check.json").read_text()) == {
        "status": "skipped", "reason": "no network"}
    assert hashlib.sha256((out / "test_gate.json").read_bytes()).hexdigest() == sha


def test_lock_precondition_variant(tmp_path):
    pre = tmp_path / "freeze.json"
    with pytest.raises(RuntimeError, match="precondition missing"):
        acquire_test_lock(tmp_path, precondition=pre)
    assert not (tmp_path / "test_look.lock").exists()
    pre.write_text("{}")
    acquire_test_lock(tmp_path, precondition=pre)  # no val_gate.json needed
    assert (tmp_path / "test_look.lock").exists()
    with pytest.raises(RuntimeError, match="test set already evaluated"):
        acquire_test_lock(tmp_path, precondition=tmp_path / "gone")  # already-evaluated is first


def test_alpaca_main_lock_dir_gate(tmp_path):
    w = tmp_path / "w.parquet"
    with pytest.raises(RuntimeError, match="test_look.lock"):
        alpaca_check.main(["--weights-file", str(w), "--lock-dir", str(tmp_path)])


def test_test_refuses_har_overlap_before_lock(env, monkeypatch):
    run(env, "freeze")
    monkeypatch.setattr(r02s, "H", 10_000)  # force spx_pos(fit[-1]) + H + 1 >= spx_pos(test[0])
    with pytest.raises(RuntimeError, match="would overlap test dates"):
        run(env, "test")
    assert not (env["out"] / "test_look.lock").exists()


def test_test_refuses_git_rev_mismatch(env):
    run(env, "freeze")
    f = env["out"] / "freeze.json"
    fz = json.loads(f.read_text())
    fz["git_rev"] = "0" * 40
    f.write_text(json.dumps(fz))
    with pytest.raises(RuntimeError, match="git rev"):
        run(env, "test")
    assert not (env["out"] / "test_look.lock").exists()


def test_test_persists_sens_pnl(env):
    run(env, "freeze")
    run(env, "test")
    assert (env["out"] / "test_pnl_sens.parquet").exists()


def test_nonsmoke_raw_key_set_mismatch():
    with pytest.raises(RuntimeError, match="recorded raw input hashes"):
        r02s._raw_keys({"raw/VIX.csv": "x"}, False)
    assert r02s._raw_keys({"raw/VIX.csv": "x"}, True) == ["raw/VIX.csv"]


def test_nonsmoke_data_end_refusal():
    from types import SimpleNamespace
    args = SimpleNamespace(smoke=False)
    with pytest.raises(RuntimeError, match="data_end/test_end"):
        r02s._build_ctx(args, {"data_end": "2026-11-19", "test_end": "2026-10-21"})


@pytest.mark.parametrize("key,val", [("smoke", True), ("feature_set", "extended"),
                                     ("cost", 2.0), ("dirty", True)])
def test_nonsmoke_r01_meta_asserts(key, val):
    from types import SimpleNamespace
    m = {"smoke": False, "feature_set": "core", "cost": 1.0, "dirty": False}
    r02s._check_r01_meta(m, SimpleNamespace(smoke=False))
    m[key] = val
    with pytest.raises(RuntimeError, match=key):
        r02s._check_r01_meta(m, SimpleNamespace(smoke=False))
    r02s._check_r01_meta(m, SimpleNamespace(smoke=True))  # smoke skips


def test_alpaca_lock_dir_accepted_and_default(tmp_path, monkeypatch):
    import volj.data.fetch as fetch
    (tmp_path / "test_look.lock").write_text("x")

    class Past(Exception):
        pass

    def stop(*a, **k):
        raise Past()

    monkeypatch.setattr(fetch, "load_raw", stop)
    with pytest.raises(Past):  # got past the lock gate
        alpaca_check.main(["--weights-file", str(tmp_path / "w.parquet"),
                           "--lock-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match="outputs/r01/core/test_look.lock"):
        alpaca_check.main(["--weights-file", str(tmp_path / "w.parquet")])


@pytest.mark.parametrize("stage", ["freeze", "test"])
def test_nonsmoke_refuses_unpinned_out(tmp_path, stage):
    out = tmp_path / "elsewhere"
    real = ROOT / "outputs" / "r02"

    def snapshot():
        if not real.exists():
            return None
        return {p.name: p.stat().st_mtime_ns for p in real.iterdir()}

    before = snapshot()
    with pytest.raises(RuntimeError, match="outputs/r02"):
        r02s.main(["--stage", stage, "--out", str(out)])
    assert not out.exists()
    assert snapshot() == before  # real outputs/r02 untouched (may exist post-test)


def test_alpaca_skips_when_raw_changed_since_freeze(env, monkeypatch):
    run(env, "freeze")
    run(env, "test")
    out = env["out"]
    sha = hashlib.sha256((out / "test_gate.json").read_bytes()).hexdigest()
    (env["data"] / "VIX.csv").write_text("changed")
    called = []
    monkeypatch.setattr(alpaca_check, "main", lambda argv: called.append(argv))
    run(env, "alpaca")
    assert not called
    assert json.loads((out / "alpaca_check.json").read_text()) == {
        "status": "skipped", "reason": "raw cache changed since freeze"}
    assert hashlib.sha256((out / "test_gate.json").read_bytes()).hexdigest() == sha
