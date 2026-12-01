import numpy as np
import pandas as pd
import pytest

from volj import config_fwd as c
from volj import r02
from volj.fwd.signal import HarModel, StaleInput, freeze_har_model, har_weight, r02_ctx


def test_har_weight_reproduces_r02_comparator():
    ctx = r02_ctx(smoke=True)
    fit = r02.fit_dates(ctx, ("train", "val"))
    at = ctx.splits["test"]
    want = r02.comparator_weights(ctx, fit, at)["har"]
    m = freeze_har_model(ctx)
    got = pd.Series([har_weight(m, ctx.spx, ctx.vix, t) for t in at], index=at)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_har_model_json_roundtrip():
    m = HarModel(0.01, (0.1, 0.2, 0.3), 0.05, 1.0)
    assert HarModel.from_json(m.to_json()) == m


def test_har_weight_stale_when_t_missing():
    ctx = r02_ctx(smoke=True)
    m = freeze_har_model(ctx)
    with pytest.raises(StaleInput):
        har_weight(m, ctx.spx, ctx.vix.iloc[:-1], ctx.vix.index[-1])


def test_har_weight_stale_when_regressor_nan():
    ctx = r02_ctx(smoke=True)
    m = freeze_har_model(ctx)
    with pytest.raises(StaleInput):
        har_weight(m, ctx.spx, ctx.vix, ctx.spx.index[0])


def test_config_fwd_values():
    assert (c.AS_BASE, c.HAR_BASE, c.HOLD, c.TARGET_DTE, c.WING_PCT) == (10, 40, 21, 30, 0.05)
    assert (c.BP_FLOOR_FRAC, c.COST_VOLPT, c.CHECKPOINT) == (0.20, 1.0, "2027-05-28")
    assert c.ORDER_PREFIX == {"always_short": "as-", "har": "har-"}
