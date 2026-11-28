"""Round-2 pre-registered constants.

Pre-registered 2026-11-27. Round-1 constants stay in volj/config.py (never edited).
"""

import numpy as np

# --- NEXT_JEPA: wider tuning grids and quantile-based S3 thresholds for future JEPA rounds ---
NEXT_JEPA_RIDGE_ALPHAS = tuple(np.logspace(-3, 6, 19))
NEXT_JEPA_LOGIT_CS = tuple(np.logspace(-6, 3, 19))
NEXT_JEPA_TAU_QUANTILES = (0.50, 0.70, 0.80, 0.90, 0.95)

# --- R1: round 1's "last-day" raw-feature VRP-timing comparator, frozen as round 1 evaluated it ---
R1_FEATURE_SET = "core"
R1_INPUT = "lastday"
R1_RIDGE_ALPHA = 1000.0
R1_COST = 1.0
R1_COST_SENS = 2.0
R1_FIT_SPLITS = ("train", "val")
R1_STD_SPLIT = "train"
DATA_END = "2026-11-20"
TEST_END = "2026-10-21"
R1_COMPARATORS = ("always_short", "term_structure", "har")
R1_DD_BENCH = "always_short"
R1_STRESS = [("2022-01-03", "2022-10-14"), ("2025-04-01", "2025-04-30")]
R1_BOOT = (21, 2000, 12345, 0.05)  # (block, n_boot, seed, alpha)
R01_DIR = "outputs/r01/core"
