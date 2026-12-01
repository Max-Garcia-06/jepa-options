"""Frozen HAR vol-timing signal for forward paper trading."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from volj import config_r02 as c
from volj import r02
from volj.controls import fit_ols, har_regressors
from volj.data.fetch import CBOE_SYMS, load_raw
from volj.gate import REPO_ROOT
from volj.pipeline import prepare, synthetic_raw, truncate_raw
from volj.config import S1_CLIP
from volj.targets import forward_rv2


class StaleInput(Exception):
    """Signal inputs are missing or incomplete for the requested date."""


@dataclass(frozen=True)
class HarModel:
    intercept: float
    beta: tuple[float, float, float]
    target_std: float
    cost: float

    def to_json(self) -> str:
        return json.dumps({"intercept": self.intercept, "beta": list(self.beta),
                           "target_std": self.target_std, "cost": self.cost})

    @classmethod
    def from_json(cls, s: str) -> HarModel:
        d = json.loads(s)
        return cls(float(d["intercept"]), tuple(float(b) for b in d["beta"]),
                   float(d["target_std"]), float(d["cost"]))


def r02_ctx(data_dir: Path | None = None, smoke: bool = False):
    """Same construction as scripts/run_r02.py::_build_ctx (panel/scaler/VRP only)."""
    if smoke:
        raw = synthetic_raw()
    else:
        raw = truncate_raw(load_raw(data_dir or REPO_ROOT / "data" / "raw", CBOE_SYMS), c.DATA_END)
    return prepare(raw, c.R1_FEATURE_SET, c.R1_COST, seeds=(0,), epochs=0, min_seeds=1)


def freeze_har_model(ctx) -> HarModel:
    fit = r02.fit_dates(ctx, c.R1_FIT_SPLITS)
    intercept, beta = fit_ols(har_regressors(ctx.spx), forward_rv2(ctx.spx), fit)
    return HarModel(float(intercept), tuple(float(b) for b in beta),
                    r02._train_std(ctx), float(ctx.cost))


def har_weight(model: HarModel, spx: pd.Series, vix: pd.Series, t: pd.Timestamp) -> float:
    if t not in spx.index or t not in vix.index:
        raise StaleInput(f"{t} missing from spx or vix")
    regs = har_regressors(spx).loc[t].to_numpy(float)
    v = float(vix.loc[t])
    if np.isnan(regs).any() or not np.isfinite(v):
        raise StaleInput(f"NaN HAR regressor or VIX at {t}")
    forecast = model.intercept + regs @ np.asarray(model.beta)
    w = (((v - model.cost) / 100.0) ** 2 - forecast) / model.target_std
    return float(np.clip(w, *S1_CLIP))


def har_weights(model: HarModel, spx: pd.Series, vix: pd.Series, at: pd.DatetimeIndex) -> pd.Series:
    """Vectorized har_weight over `at`; raises StaleInput on any missing/NaN date."""
    at = pd.DatetimeIndex(at)
    if not at.isin(spx.index).all() or not at.isin(vix.index).all():
        raise StaleInput("dates missing from spx or vix")
    regs = har_regressors(spx).loc[at]
    v = vix.loc[at].to_numpy(float)
    if regs.isna().any().any() or not np.isfinite(v).all():
        raise StaleInput("NaN HAR regressor or VIX")
    forecast = model.intercept + regs.to_numpy(float) @ np.asarray(model.beta)
    w = (((v - model.cost) / 100.0) ** 2 - forecast) / model.target_std
    return pd.Series(np.clip(w, *S1_CLIP), index=at)
