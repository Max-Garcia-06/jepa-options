import numpy as np
import pytest

from volj.config import LOGIT_CS, RIDGE_ALPHAS
from volj.pipeline import prepare, synthetic_raw, tune
from volj.train import pretrain


@pytest.fixture(scope="module")
def smoke():
    ctx = prepare(synthetic_raw(), "core", 1.0, (0, 1), 1, 1)
    pos = ctx.dates.get_indexer(ctx.splits["train"])
    encs = [pretrain(ctx.X, pos, seed=k, epochs=1) for k in ctx.seeds]
    return ctx, encs


# Captured with the pre-change code at commit a9c61f0 on this same smoke ctx/encoders.
ROUND1_TUNE_GOLDEN = {
    "inner_crash_threshold": -0.016819780149312256,
    "probe": {
        "jepa0": {"ridge": 1000.0, "logit": 0.001},
        "jepa1": {"ridge": 31.622776601683793, "logit": 0.001},
        "pca": {"ridge": 316.22776601683796, "logit": 0.001},
        "lastday": {"ridge": 1000.0, "logit": 0.001},
    },
    "s3": {"jepa": {"tau": 0.2, "h": 0.1}, "pca": {"tau": 0.15, "h": 0.1},
           "lastday": {"tau": 0.15, "h": 0.1}},
}


def test_tune_defaults_reproduce_round1(smoke):
    ctx, encs = smoke
    assert tune(ctx, encs) == ROUND1_TUNE_GOLDEN
    assert tune(ctx, encs, RIDGE_ALPHAS, LOGIT_CS, None) == ROUND1_TUNE_GOLDEN


def test_tune_custom_grids_and_quantiles(smoke):
    ctx, encs = smoke
    out = tune(ctx, encs, ridge_grid=(1.0, 10.0), logit_grid=(0.1, 1.0), tau_quantiles=(0.5, 0.9))
    for v in out["probe"].values():
        assert v["ridge"] in (1.0, 10.0) and v["logit"] in (0.1, 1.0)
    assert set(out["s3"]) == {"jepa", "pca", "lastday"}


def test_config_r02_next_values():
    from volj import config_r02 as c
    assert c.NEXT_JEPA_RIDGE_ALPHAS == tuple(np.logspace(-3, 6, 19))
    assert c.NEXT_JEPA_LOGIT_CS == tuple(np.logspace(-6, 3, 19))
    assert c.NEXT_JEPA_TAU_QUANTILES == (0.50, 0.70, 0.80, 0.90, 0.95)
