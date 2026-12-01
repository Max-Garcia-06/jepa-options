# Pre-registered 2026-11-30. Frozen: any change needs a new dated pre-registration.
from volj.config import H as _H

AS_BASE = 10
HAR_BASE = 40
HOLD = 21  # trading days; must equal volj.config.H
assert HOLD == _H, f"HOLD {HOLD} != volj.config.H {_H}"
TARGET_DTE = 30  # calendar days
WING_PCT = 0.05

RUN_OPEN_ET = (15, 35)
ENTRY_SUBMIT_ET = (15, 45)
ENTRY_CANCEL_ET = (15, 55)
NO_ORDERS_AFTER_ET = (15, 58)

BP_FLOOR_FRAC = 0.20
COST_VOLPT = 1.0
CHECKPOINT = "2027-05-28"
MECH_MIN_RUN_FRAC = 0.90
MECH_MIN_CORR = 0.70
BOOT = (21, 2000, 12345, 0.05)  # (block, n_boot, seed, alpha)

BOOKS = ("always_short", "har")
ORDER_PREFIX = {"always_short": "as-", "har": "har-"}

OUT_DIR = "outputs/fwd"
LIVE_DATA_DIR = "data/live"

SKIP_REASONS = ("missed", "unfilled", "insufficient_bp", "stale_input", "no_contract",
                "no_quote", "early_close", "late", "zero_contracts")
