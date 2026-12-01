# Forward Paper Trading — HAR vs Always-Short (iron butterflies on Alpaca) — Design

Date: 2026-11-30. Owner: Max. Status: draft for approval.

## 1. Intent

Historical daily index-vol data is spent (round 1 val, round 2 test). The only
clean evidence left for a daily index-vol timing rule is days that haven't
happened yet. Run the round-2 **HAR** VRP-timing rule (the strongest comparator
in the round-2 test: Sharpe 1.24) forward on the Alpaca **paper** account, next
to an **always-short** benchmark book, starting after this design is frozen.

Two purposes, honestly ranked:
1. **Mechanics** (what a few months can actually show): does the daily pipeline
   run reliably; do real quotes/fills/hedges behave like the backtest's P&L
   proxy; what is slippage vs the proxy's 1 vol-pt cost.
2. **Signal evidence** (accumulates slowly): HAR book vs always-short book on
   never-seen days. A few months cannot statistically validate a Sharpe-~1
   rule; the report must say so.

Paper only. Going live is a separate, later decision for Max (and needs a
broker that approves options; IBKR reapply ≥ 2026-12-22).

## 2. Constraint that shapes the trade

Alpaca does not support uncovered short options at any level (support pages,
checked 2026-11-30). A naked short straddle — what the backtests model — cannot
be placed. Max chose (2026-11-30) **iron butterflies with real paper orders,
plus a shadow log of the plain straddle's quotes** so results stay comparable
with the backtest proxy. Any live retail version will likely face the same
defined-risk restriction, so the butterfly is the realistic structure to test.

## 3. Goals / non-goals / anti-goals

Goals: frozen pre-registered rules committed before the first order; a daily
job on Max's Mac that enters, hedges, exits and logs both books; per-book
ledger independent of Alpaca's netted positions; shadow naked-straddle log;
weekly/checkpoint report script.

Non-goals: live trading; any new model, refit or re-tuning; JEPA; other
strategies; intraday logic beyond the one pre-close run; a UI.

Anti-goals: any order on a live (non-paper) endpoint; changing the frozen rules
after the first trade without a new dated pre-registration; silently skipping
days (every missed or unfilled entry is logged); editing `volj/config.py` or
`volj/config_r02.py`.

## 4. Frozen strategy rules (pre-registered; `volj/config_fwd.py`)

**Signal (computed from closes of day t; traded day t+1):** t is the previous
trading day; the run on day t+1 (~15:40 ET) uses t's closes. If the Cboe VIX
CSV or SPX series lacks t's close at run time, the entry is skipped and logged
`stale_input` — never a stale value. *(Builder-check answer.)*
- HAR model = the round-2 comparator exactly: `har_vrp(spx, vix, fit_on, at,
  cost=1.0)` with `fit_on` = round-2 train ∪ val signal dates (2008–2020) on the
  round-1 raw cache, `target_std` = std of train VRP. Weight
  `w_t = s1_weights(...)` = clip(pred / target_std, 0, 2).
- Freeze it as numbers: a one-off `freeze` step writes `outputs/fwd/har_model.json`
  (intercept, 3 coefficients, target_std, cost, source hashes) and asserts it
  reproduces round-2 `test_weights.parquet["har"]` to 1e-10. Live runs load the
  JSON; they never refit.
- Live inputs: SPX close (yfinance ^GSPC) for the HAR regressors (needs ≥ 22
  past returns) and VIX close (Cboe CSV) at t. Signal for t requires both t
  closes present (partial-bar rule as existing `fetch.py`).
- Always-short book: weight 1 every day.

**Position (per book, per entry day):**
- Contracts: always-short `n = AS_BASE = 10` daily; HAR `n = round(HAR_BASE * w)`
  with `HAR_BASE = 40`. Round-2 test HAR weights: mean 0.08, zero on 58% of days,
  so `HAR_BASE = 10` would round to 0 almost always; 40 gives ~3 butterflies/day
  on average and keeps the signal's shape. Worst case (w near 2 for weeks) is
  bounded by the buying-power guard (§5), which skips and logs.
  *(My call — Sharpe is scale-free, and drawdown is compared exposure-matched,
  §8.)*
- Butterfly: SPY, expiry = listed expiry nearest 30 calendar days with ≥ 21
  trading days to expiry (same rule as `alpaca_check.fetch_straddle`);
  short call + short put at strike = SPY price rounded to $1 at order time;
  long call at the listed strike nearest +5%, long put nearest −5% of that
  price. If no expiry meets the rule or a leg isn't listed: skip and log
  `no_contract` (no widening). *(My call.)*
- One order per book (always-short first, then HAR), tagged via
  `client_order_id` prefix `as-` / `har-`; fills attributed per order.
  *(My call — clean attribution; paper fills cost nothing.)*
- Entry: one 4-leg multi-leg limit order at the net mid credit, submitted
  ~15:45 ET; if not filled by 15:55 ET, cancel → entry logged as `unfilled`
  (no chasing).
- Exit: buy back the whole butterfly (multi-leg, limit at mid, same window) on
  the 21st trading day after entry; unfilled exits retry each following run,
  then fall back to market on the last trading day before expiry.
- Hedge: once per run, after entries/exits, trade SPY shares so each book's net
  delta (Black-Scholes delta from quote mid IVs, as `alpaca_check.bs_delta`) is
  ≈ 0; round to whole shares. Hedges tracked per book in the ledger; the
  account holds the net.
- Early assignment (American SPY): reconcile account vs ledger every run; any
  assignment/exercise is recorded, the stock leg is closed in that run, and the
  tranche is flagged.

**Shadow log (no orders):** each run records the ATM call/put symbols (same
expiry/strike as the day's butterfly) and their indicative bid/ask, even on
days the book trades 0 contracts; the report rebuilds the naked short straddle
P&L from those contracts' daily bars and compares it with the backtest proxy.

**Prices and marks** — see §5a (quote feed).

**Amendment 2026-12-01 (before freeze, no trades yet):** expiry must have
≥ HOLD+1 sessions after entry so the exit day is strictly before expiry day;
tranches past expiry are marked expired and never traded. (Reason: Alpaca
starts its expiry sweep at 15:30 ET on expiration day, before our 15:45 exit,
and an order on an expiring contract can be rejected. HOLD stays 21, so the
comparison with the shadow and proxy is unchanged.) Consequences pinned in
code: `pick_expiry` requires `n_sessions(entry, expiry) >= HOLD + 1`; a
tranche (open or assigned-pending) whose expiry is on or before today is set
to status `expired`, excluded from exits, hedges and expected positions,
logged as event `expired_open` with a notification, and the run continues.
Report conventions fixed in the same amendment: the exposure-matched
always-short scale is HAR realized mean contracts / always-short realized
mean contracts (§8 wording, not the nominal `AS_BASE`); `n_sessions` for the
90% run criterion counts sessions from the first run through `asof`,
excluding `asof` when no run row exists for it; the center strike uses
Python `round(spot)` (banker's rounding at exact .5, as in `alpaca_check`).

## 5. Account and sizing

- Max creates a **new paper account** with a larger balance (target $1,000,000;
  Alpaca's docs say resets/new paper accounts take an arbitrary balance — Max
  verifies in the dashboard) and puts its keys in `.env`. Rough max-loss margin:
  always-short ≈ 210 open butterflies × ~$1.5k ≈ $315k; HAR typically < 10% of
  that.
- Pre-trade check: skip a book's entry (logged `insufficient_bp`) if options
  buying power after the order would fall below 20% of equity.
- Hard guard: the job refuses to run unless the client is `paper=True` and the
  account endpoint is the paper one.

## 5a. Quote feed

Checked 2026-11-30: the account has Alpaca's free **indicative** options feed
(OPRA real-time returns "OPRA agreement is not signed"; it needs the paid Algo
Trader Plus plan). Indicative quotes are adjusted, not true NBBO (sample: ATM
Dec SPY call 54.69 / 59.25), and Alpaca says not to use them for trading
decisions. Daily option bars are built from OPRA data and are free once 15
minutes old. **Max chose the free path (2026-11-30):**
- Order limit prices and hedge deltas (IV from quote mid) use the indicative
  feed at run time. Slippage-vs-mid is reported as approximate.
- All P&L marks, the shadow straddle and the proxy-fidelity series use daily
  option bars (OPRA-derived), fetched on a later run — the same source as the
  round-1/2 Alpaca checks.
- Real-time OPRA (Algo Trader Plus, ~$99/mo, unverified) is deferred to any
  future go-live rehearsal.

## 6. Schedule (Max's Mac)

- `launchd` agent runs the job weekdays at 12:40 PT (15:40 ET); `pmset repeat
  wakeorpoweron` at 12:35 (Max runs once with sudo). Works when plugged in;
  lid-closed on battery = missed day.
- The job: exits immediately if Alpaca's market calendar says closed; refuses
  to place entries after 15:58 ET; early-close days (13:00 ET) are skipped for
  entries and logged.
- Missed run → next run does exits due (including overdue ones), hedges, and
  logs the missed entry date as `missed`. No back-filling of entries.
- On any exception: write the error to the day's log and post a macOS
  notification.

## 7. Records

`outputs/fwd/` (gitignored):
- `ledger.sqlite` (or parquet): tranches (book, entry date, legs, contracts,
  fill credit, exit debit, status), hedges, assignments.
- `runs/<date>.json`: signal inputs and weights, orders and fills, hedge trades,
  shadow quotes, skips with reasons, account equity/BP.
- `freeze.json`: git rev, config_fwd sha256, har_model.json sha256, first-trade
  date.

## 8. Evaluation (pre-registered now)

- `scripts/fwd_report.py` (any time, read-only): per book daily marked-to-mid
  P&L, Sharpe, max drawdown, exposure; HAR − always-short daily P&L with block
  bootstrap CI (21-day blocks, 2000 reps, seed 12345); fill slippage vs mid;
  counts of missed / unfilled / insufficient_bp / stale_input / no_contract /
  assignments.
- **Proxy fidelity series (defined now):** for the always-short book only, the
  shadow naked straddle P&L (delta-hedged, vega-scaled to variance units with
  `alpaca_check.vega_scale`, laddered /21 — exactly as `run_check`) vs the
  backtest proxy `short_var_ladder_pnl` on the same entry days. This is the
  "real" in the mechanics criterion. Butterfly-vs-shadow and butterfly-vs-proxy
  correlations are also reported, not gated. *(My call — keeps the number
  comparable with rounds 1–2: 0.82 / 0.86.)*
- **Checkpoint: 2027-05-28** (~6 months). Report-only verdicts, written now:
  - *Mechanics OK* = ≥ 90% of trading days ran; real-vs-proxy daily corr ≥ 0.7.
  - *Signal "keep watching"* = HAR book Sharpe ≥ always-short book Sharpe and
    HAR max drawdown ≤ max drawdown of always-short scaled to HAR's realized
    mean contracts (exposure-matched, as `r02.evaluate`), both in dollars. This is **not** proof; the
    report states the CI and that 6 months is underpowered.
  - Any decision to go live, extend, or change rules is Max's, after the
    checkpoint, with a new dated pre-registration if rules change.

## 9. Approaches considered

- **Real iron-butterfly orders + shadow straddle log (chosen by Max).**
- Shadow log only (no orders): exact backtest match, no margin; tests no order
  handling. Rejected by Max.
- Butterflies only: simplest; no clean link to the backtest. Rejected.
- XSP/SPX index options (European, no early assignment): Alpaca paper has a
  reported XSP settlement bug and existing code is SPY-based. Not chosen.
- Run location: Max chose his Mac (over the Windows box / a $5 cloud VM).

## 10. Left to the builder

Ledger storage format, module layout (reuse `volj.alpaca_check` helpers),
logging format, how the bootstrap/report code is shared with `volj.gate`,
retry/backoff details, test fixtures (all Alpaca calls mocked in tests).
