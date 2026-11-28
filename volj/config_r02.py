"""Round-2 pre-registered constants.

Pre-registered 2026-11-27. Round-1 constants stay in volj/config.py (never edited).
"""

import numpy as np

# --- NEXT_JEPA: wider tuning grids and quantile-based S3 thresholds for future JEPA rounds ---
NEXT_JEPA_RIDGE_ALPHAS = tuple(np.logspace(-3, 6, 19))
NEXT_JEPA_LOGIT_CS = tuple(np.logspace(-6, 3, 19))
NEXT_JEPA_TAU_QUANTILES = (0.50, 0.70, 0.80, 0.90, 0.95)
