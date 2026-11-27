# Round 2 — Raw-Feature VRP Timing (pre-registered test) + Round-1 Fixes — Design

Date: 2026-11-27. Owner: Max. Status: draft for approval.

## 1. Intent

Spend the untouched test set (2021-01-04 → 2026-10-21) **once** on the single
most promising lead from round 1: the raw-feature VRP-timing model that was a
comparator in round 1 (val Sharpe 1.00 vs always-short −0.23). If it passes, it
becomes the candidate for Tier 3 (≈2 months Alpaca paper trading — a separate,
later decision for Max). Also fix the round-1 defects so future JEPA rounds
start clean.

Honesty constraint: the strategy was chosen *after* seeing its val result, so
val is not evidence for it. The test set is the only valid evidence. The model
is frozen exactly as val evaluated it (Max's decision, option 1); nothing is
re-tuned.

## 2. Success / failure

- **Pass (Tier 2, test):** all of G2 and G3 below. Pass → report recommends
  Tier 3 paper trading; Max decides.
- **Fail:** report says so; the lead is closed. No second test look exists for
  this data window.

## 3. Goals / non-goals / anti-goals

Goals: frozen strategy definition committed before any test computation; one
test evaluation behind the existing lock/preflight/pinning machinery;
post-lock Alpaca real-option check of the strategy; round-1 fixes.

Non-goals: JEPA, new features, re-tuning, other strategies, paper/live trading.

Anti-goals: any change to the frozen definition after the lock; any test-period
number computed before the lock (beyond the model-free always-short Alpaca run
already done in round 1); editing `volj/config.py` (round-1 pre-registration).

## 4. Frozen strategy "R1" (pre-registered)

- Features: round-1 **core** set, built and z-scored exactly as round 1
  (`build_panel(raw, "core")`, scaler fit on train dates).
- Input: last-day feature row at signal date t (`lastday_control`).
- Model: `StandardScaler` + `Ridge(alpha=1000.0)` (`fit_probe("ridge", ..., 1000.0)`).
- Target: VRP at cost 1.0 vol pt (`vrp_target`), as round 1.
- Fit dates: train ∪ val signal dates (embargoed `split_dates`), i.e. 2008 → 2020.
- Position: `s1_weights(pred, target_std)` with `target_std` = std of **train**
  VRP (as round 1's test-stage convention); clip [0, 2].
- P&L: `short_var_ladder_pnl` at cost 1.0, weights nonzero only on test signal
  dates, P&L window 2021-01-04 → recorded data end (2026-11-20).
- Data: the round-1 raw cache, pinned by sha256 and truncated to data end
  2026-11-20 (same files the round-1 val run recorded).

## 5. Comparators (same engine, same window, same cost)

- `always_short` (weight 1), `term_structure` (VIX < VIX6M), `har` (HAR VRP,
  fit on train ∪ val, VIX at t — round-1 C2 fix), each through the R1 position
  rule where applicable (HAR → `s1_weights` with the same `target_std`).

## 6. Gate (fixed now)

- **G2:** R1 net Sharpe > Sharpe of each comparator (strict; ties fail), **and**
  R1 max drawdown ≤ always-short max drawdown, both on the same P&L window
  (2021-01-04 → 2026-11-20). Comparator positions: always-short weight 1;
  term-structure binary 0/1; HAR through `s1_weights` with R1's `target_std`.
- **G3:** R1 loss ≤ always-short loss in each window 2022-01-03 → 2022-10-14 and
  2025-04-01 → 2025-04-30.
- Single hypothesis → no multiple-comparison correction.

**Reported, not gating (decided now so they can't be cherry-picked later):**
- Block-bootstrap (21-day blocks, 2000 reps, seed 12345) 95% CI of the mean
  daily P&L difference R1 − always_short.
- **Exposure-matched comparison:** always-short scaled to R1's mean weight;
  Sharpe and stress losses. (Round 1 showed low exposure alone passes G3.)
- Mean/median weight, fraction of days with zero weight.
- Cost sensitivity at 2.0 vol pt (all of the above recomputed; P&L cost only).
- Per-year Sharpe 2021…2026.
- Alpaca real-option check of R1's weights (post-lock), 2024-02-01 → test end:
  daily corr, cumulative sign agreement, beta, entries used/skipped.

## 7. Mechanics

- `volj/config_r02.py`: every value in §4–§6 as constants (frozen; committed
  before the test stage runs; header: "Pre-registered 2026-11-27").
- `scripts/run_r02.py` with stages `freeze`, `test`, `alpaca`:
  - `freeze` (no test data): load round-1 raw cache; **require** every raw-file
    sha256 to equal round 1's `outputs/r01/core/val_gate.json`
    `meta.input_sha256` (refuse on mismatch — verified equal 2026-11-27);
    **require** round-1 meta `data_end`/`test_end` == config_r02 constants
    `DATA_END = "2026-11-20"`, `TEST_END = "2026-10-21"`; **sanity check**:
    refit R1 on train only and recompute its val-period Sharpe — must match
    round 1's persisted `val_pnl.parquet` column `S1__lastday` Sharpe (0.998)
    to 1e-6, else refuse (proves the frozen definition is the evaluated model;
    uses no test data). Then record raw hashes, data/test end, git rev,
    config_r02 sha256 into `outputs/r02/freeze.json`; refuse dirty tree; refuse
    if `freeze.json` exists. *(Builder-check calls.)*
  - `alpaca` (separate stage, post-lock only): runs `volj.alpaca_check` with
    `--weights-file outputs/r02/test_weights.parquet` (R1 column); the
    weights-file gate must accept `outputs/r02/test_look.lock`. Network or data
    failure → `alpaca_check.json` records `{"status": "skipped", "reason": ...}`
    and never affects the gate result. *(Builder-check call.)*
  - `test`: preflight (freeze.json present; hashes, config_r02 sha, git clean;
    pre-lock validity checks; fit R1 and HAR on train ∪ val — no test data) →
    `acquire_test_lock(outputs/r02)` → truncate to data end → compute → persist
    weights/P&L parquet → gates → `test_gate.json/.md`. Post-lock exceptions
    write `test_failed.json`.
- Reuse round-1 modules; new code only for the R1/comparator wiring and the
  reported-only metrics. Output dir `outputs/r02/` (own lock).
- `acquire_test_lock` requires an eligible val gate; for r02 the "val
  eligibility" is replaced by `freeze.json` existing — implement as a lock
  variant that checks freeze.json instead (don't fake a val_gate.json).

## 8. Round-1 fixes (before R1 work)

1. **Cost-sensitivity block empty** (bug): builder finds the root cause first
   (report it), fixes it in `volj/pipeline.py` + regression test. Round 1's val
   gate cannot be rerun (guard), so add `--stage cost-sens` to `run_round1.py`
   that writes `cost_sensitivity.json` beside the val gate for **S1, S2, S3**,
   reusing the persisted `params.json`, encoders and raw cache (all present),
   report-only; never touches `val_gate.json`. *(Builder-check call.)*
2. **S3 τ grid can't fire near base rate** (design): for future JEPA rounds,
   τ is chosen from quantiles {0.50, 0.70, 0.80, 0.90, 0.95} of the inner-select
   predicted probabilities instead of fixed levels.
3. **Regularization grid edge** (design): future rounds use ridge α ∈
   logspace(−3, 6, 19), logistic C ∈ logspace(−6, 3, 19); log a warning when the
   selected value is at either edge.
   Items 2–3: pipeline functions take grids as parameters (default = round-1
   values so round 1 reproduces exactly); new values live in
   `volj/config_r02.py` under `NEXT_JEPA_*`. `volj/config.py` is not edited.

## 9. Approaches considered

- **A — new round-2 entry point reusing round-1 modules (chosen).**
- B — bolt onto the round-1 run. Rejected: mixes two pre-registrations, touches
  round-1 lock semantics.
- C — standalone script. Rejected: re-implements P&L/gate code, the most
  bug-prone part.

## 10. Left to the builder

File-internal structure, logging, report formatting, test fixtures.
