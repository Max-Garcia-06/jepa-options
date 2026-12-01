from pathlib import Path

import volj.train as train

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "volj/embed.py", "volj/controls.py", "volj/probes.py",
    "volj/strategies.py", "volj/gate.py", "volj/pipeline.py", "volj/alpaca_check.py",
    "volj/r02.py", "volj/config_fwd.py", "volj/fwd/__init__.py", "volj/fwd/signal.py", "volj/fwd/broker.py",
    "volj/fwd/contracts.py", "volj/fwd/ledger.py", "volj/fwd/run.py", "volj/fwd/orders.py", "volj/fwd/report.py",
    "scripts/run_round1.py", "scripts/run_r02.py",
    "scripts/fwd.py", "scripts/fwd_launchd.py",
]


def test_inference_code_never_touches_target_encoder():
    for rel in FILES:
        p = ROOT / rel
        assert p.exists(), f"{rel} listed in FILES but missing"
        src = p.read_text()
        for bad in ("target_enc", "tgt_enc", "EMA"):
            assert bad not in src, f"{bad!r} found in {rel}"


def test_train_exposes_no_public_target_name():
    assert not [n for n in dir(train) if not n.startswith("_") and "target" in n.lower()]
