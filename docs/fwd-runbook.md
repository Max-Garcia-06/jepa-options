# Forward paper trading runbook

Frozen HAR vol-timing rule plus an always-short benchmark, traded as SPY iron butterflies on Alpaca paper.

## Setup (once)
1. Create a new Alpaca paper account (~$1M). Put its keys in `.env` as `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (never commit `.env`).
2. Merge to main, clean tree, then freeze: `uv run --frozen scripts/fwd.py --stage freeze`.
   It checks the raw-data hashes against `outputs/r02/freeze.json`, refits the HAR model, requires it to reproduce `outputs/r02/test_weights.parquet` ("har") to 1e-10, and writes `outputs/fwd/har_model.json` and `outputs/fwd/freeze.json`. Freeze never re-runs.
3. On a trading day between 15:35 and 15:58 ET (outside that window the dry run returns `too_early` or `late` and exercises nothing), once: `uv run --frozen scripts/fwd.py --stage run --dry-run`. Read `outputs/fwd/runs/<date>.json`; no orders are placed and the ledger is untouched.
4. Install the agent: `uv run --frozen scripts/fwd_launchd.py --install` (runs `launchctl bootstrap gui/<uid>`). Preview with `--print`.
5. Wake the Mac before the run; run yourself: `sudo pmset repeat wakeorpoweron MTWRF 12:35:00`.

The agent fires Mon-Fri at 12:40 local time (15:40 ET when the Mac is on Pacific time). `run` refuses if `config_fwd.py`, `volj/fwd/signal.py`, `volj/fwd/contracts.py` or `har_model.json` differ from the freeze, and refuses a `--smoke` freeze. Each run JSON records the git rev, dirty flag and sha256 of `run.py` and `orders.py` (operational code is not pinned, only logged). Any failure of the run stage, including before the broker is built, raises a macOS notification and writes `runs/<date>.json` with the error; a `too_early` or `late` outcome also notifies.

## Daily checks
- `outputs/fwd/runs/<date>.json`: `status` should be `done`; look at `signal`, `orders`, `events`, and any `error`.
- `outputs/fwd/launchd.log` for crashes. A failed run also raises a macOS notification.
- A rerun the same day is a no-op (`already_ran`).

## Reading the report
`uv run --frozen scripts/fwd.py --stage report` writes `outputs/fwd/report.json` and `report.md`: per-book P&L stats (always_short, har), mean contracts, HAR vs always-short difference with bootstrap CI, proxy and shadow-straddle comparisons, and the pre-registered checkpoint verdict (checkpoint 2027-05-28). Treat results before the checkpoint as descriptive.

## Stopping
`uv run --frozen scripts/fwd_launchd.py --uninstall` removes the agent. Open positions stay on the paper account; close them manually or let them expire. Remove the wake schedule with `sudo pmset repeat cancel`.
