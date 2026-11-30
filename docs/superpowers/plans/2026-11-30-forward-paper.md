# Forward Paper Trading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A daily job on Max's Mac that trades the frozen round-2 HAR rule and an always-short benchmark as SPY iron butterflies on the Alpaca paper account, keeps a per-book ledger and a shadow straddle log, and a report script that scores both books against the pre-registered checkpoint.

**Architecture:** New package `volj/fwd/` with one module per responsibility (frozen signal, broker boundary, contract math, ledger, daily run, report) behind a `Broker` protocol so every test runs on a fake broker with no network. `scripts/fwd.py` exposes `freeze`, `run [--dry-run]` and `report` stages; `scripts/fwd_launchd.py` generates the launchd agent. Constants are pre-registered in `volj/config_fwd.py`.

**Tech Stack:** Python 3 / uv, pandas, numpy, scipy (brentq), sqlite3 (stdlib), alpaca-py, zoneinfo, launchd.

**Spec:** `docs/superpowers/specs/2026-11-30-forward-paper-design.md`

## Global Constraints

- Paper only: every Alpaca client is built with `paper=True`; the run refuses to do anything if the account is not a paper account (`AlpacaBroker` checks the trading base URL contains `paper-api`).
- Never edit `volj/config.py` or `volj/config_r02.py`. Never write to `data/raw/`, `outputs/r01/`, `outputs/r02/`.
- Live market data cache goes to `data/live/` (add to `.gitignore`); run outputs to `outputs/fwd/`.
- All Alpaca access goes through the `Broker` protocol (Task 2). Tests never touch the network; they use `tests/fwd_fakes.py::FakeBroker`.
- All times are US/Eastern via `zoneinfo.ZoneInfo("America/New_York")`; Mac local time is irrelevant to logic.
- Pre-registered values (exact): `AS_BASE = 10`, `HAR_BASE = 40`, `HOLD = 21` trading days, `TARGET_DTE = 30` calendar days, `WING_PCT = 0.05`, entry submit 15:45 ET, cancel 15:55 ET, no new orders after 15:58 ET, run window opens 15:35 ET, `BP_FLOOR_FRAC = 0.20`, `COST_VOLPT = 1.0`, `CHECKPOINT = "2027-05-28"`, `MECH_MIN_RUN_FRAC = 0.90`, `MECH_MIN_CORR = 0.70`, bootstrap `(block=21, n_boot=2000, seed=12345, alpha=0.05)`, client order id prefixes `as-` / `har-`.
- Skip reasons (exact strings): `missed`, `unfilled`, `insufficient_bp`, `stale_input`, `no_contract`, `no_quote`, `early_close`, `late`, `zero_contracts`.
- Run tests with `uv run --frozen pytest -q -W error`. Never commit `.env`.
- Add every new `volj/fwd/*.py` and `scripts/fwd*.py` to `FILES` in `tests/test_isolation.py`.

## Review Focus

1. **Second run on the same day** (launchd fires again, or Max reruns by hand) — must not enter, exit or hedge twice. Pinned in Task 5 (`test_rerun_same_day_is_noop`).
2. **Partial fill at cancel time** — ledger records only the filled contracts; zero filled → `unfilled`. Pinned in Task 5 (`test_partial_fill_records_filled_qty`).
3. **A leg with no usable quote** (bid 0, ask < bid, missing) — no order, skip `no_quote`; shadow row still written. Pinned in Task 3 (`test_mid_rejects_bad_quotes`) and Task 5 (`test_bad_quote_skips_with_no_quote`).
4. **Mac wakes late** (run starts after 15:58 ET) — no orders of any kind, both books logged `late`. Pinned in Task 5 (`test_late_run_places_no_orders`).
5. **Account holds something the ledger doesn't** (manual trade, assignment, leftover contract) — reconcile logs an event and never trades a symbol the ledger doesn't own. Pinned in Task 5 (`test_reconcile_ignores_unknown_symbols`).

---

### Task 1: Pre-registered constants and frozen HAR signal

**Files:**
- Create: `volj/config_fwd.py`, `volj/fwd/__init__.py`, `volj/fwd/signal.py`
- Modify: `.gitignore` (add `data/live/`), `tests/test_isolation.py` (FILES)
- Test: `tests/test_fwd_signal.py`

**Interfaces:**
- Consumes: `volj.r02.fit_dates`, `volj.r02._train_std`, `volj.r02.comparator_weights`, `volj.controls.har_regressors`, `volj.controls.fit_ols`, `volj.targets.forward_rv2`, `volj.pipeline.prepare/truncate_raw/synthetic_raw`, `volj.data.fetch.load_raw/CBOE_SYMS`, `volj.config_r02` (`R1_FEATURE_SET`, `R1_COST`, `R1_FIT_SPLITS`, `DATA_END`).
- Produces:
  - `volj/config_fwd.py`: every Global Constraints value as a module constant (names as written there, plus `RUN_OPEN_ET = (15, 35)`, `ENTRY_SUBMIT_ET = (15, 45)`, `ENTRY_CANCEL_ET = (15, 55)`, `NO_ORDERS_AFTER_ET = (15, 58)`, `BOOT = (21, 2000, 12345, 0.05)`, `BOOKS = ("always_short", "har")`, `ORDER_PREFIX = {"always_short": "as-", "har": "har-"}`, `OUT_DIR = "outputs/fwd"`, `LIVE_DATA_DIR = "data/live"`, `SKIP_REASONS` tuple). Header comment: `# Pre-registered 2026-11-30. Frozen: any change needs a new dated pre-registration.`
  - `@dataclass(frozen=True) class HarModel: intercept: float; beta: tuple[float, float, float]; target_std: float; cost: float` with `to_json() -> str` and `@classmethod from_json(s: str) -> HarModel`.
  - `class StaleInput(Exception)`.
  - `r02_ctx(data_dir: Path | None = None, smoke: bool = False) -> Ctx` — same construction as `scripts/run_r02.py::_build_ctx` non-smoke path (load raw, truncate at `config_r02.DATA_END`, `prepare(..., seeds=(0,), epochs=0, min_seeds=1)`); `smoke=True` uses `synthetic_raw()` without truncation.
  - `freeze_har_model(ctx) -> HarModel` — fit on `r02.fit_dates(ctx, R1_FIT_SPLITS)` with `fit_ols(har_regressors(ctx.spx), forward_rv2(ctx.spx), fit)`, `target_std = r02._train_std(ctx)`, `cost = ctx.cost`.
  - `har_weight(model: HarModel, spx: pd.Series, vix: pd.Series, t: pd.Timestamp) -> float` — `clip((((vix[t]-cost)/100)**2 - (intercept + regs_t·beta)) / target_std, 0, 2)`; raises `StaleInput` if `t` missing from either series or any regressor is NaN.

- [ ] **Step 1: Write failing tests** in `tests/test_fwd_signal.py`:

```python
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
    ctx = r02_ctx(smoke=True); m = freeze_har_model(ctx)
    with pytest.raises(StaleInput):
        har_weight(m, ctx.spx, ctx.vix.iloc[:-1], ctx.vix.index[-1])

def test_config_fwd_values():
    assert (c.AS_BASE, c.HAR_BASE, c.HOLD, c.TARGET_DTE, c.WING_PCT) == (10, 40, 21, 30, 0.05)
    assert (c.BP_FLOOR_FRAC, c.COST_VOLPT, c.CHECKPOINT) == (0.20, 1.0, "2027-05-28")
    assert c.ORDER_PREFIX == {"always_short": "as-", "har": "har-"}
```

- [ ] **Step 2:** Run `uv run --frozen pytest -q -W error tests/test_fwd_signal.py` — expect ImportError/FAIL.
- [ ] **Step 3:** Implement `volj/config_fwd.py` and `volj/fwd/signal.py` per Interfaces; add `data/live/` to `.gitignore`; add files to isolation `FILES`.
- [ ] **Step 4:** Run the test file, then the full suite — all PASS.
- [ ] **Step 5:** Commit `feat(fwd): pre-registered config and frozen HAR signal`.

---

### Task 2: Broker boundary (Alpaca adapter + fake)

**Files:**
- Create: `volj/fwd/broker.py`, `tests/fwd_fakes.py`
- Test: `tests/test_fwd_broker.py`

**Interfaces:**
- Produces (in `volj/fwd/broker.py`):
  - Dataclasses (frozen): `Session(open: datetime, close: datetime)`; `Account(equity: float, options_bp: float, is_paper: bool)`; `Contract(symbol: str, expiry: date, strike: float, kind: Literal["call","put"])`; `Quote(bid: float, ask: float)`; `Leg(symbol: str, side: Literal["buy","sell"], ratio: int = 1)`; `OrderState(status: str, filled_qty: int, filled_avg_price: float | None)`.
  - `class Broker(Protocol)` with: `now() -> datetime` (aware, ET); `session(day: date) -> Session | None`; `sessions(start: date, end: date) -> list[date]` (inclusive, trading days); `account() -> Account`; `spy_price() -> float`; `list_contracts(expiry_gte: date, expiry_lte: date, strike_gte: float, strike_lte: float) -> list[Contract]`; `quotes(symbols: list[str]) -> dict[str, Quote]` (missing symbols absent); `submit_mleg(legs: list[Leg], qty: int, net_credit: float | None, client_order_id: str) -> str` (`net_credit` > 0 means we receive; `None` = market); `submit_stock(qty: int, client_order_id: str) -> str` (signed qty, market, SPY); `order(order_id: str) -> OrderState`; `cancel(order_id: str) -> None`; `positions() -> dict[str, float]`; `daily_bars(symbols: list[str], start: date, end: date) -> dict[str, pd.Series]`; `sleep_until(t: datetime) -> None`.
  - `class AlpacaBroker` implementing it with `TradingClient(paper=True)`, `OptionHistoricalDataClient` (indicative feed for quotes; bars as in `alpaca_check._daily_closes`), `StockHistoricalDataClient`. Constructor takes `keys: tuple[str, str]` (from `alpaca_check.load_keys`). `account().is_paper` = trading client base URL contains `paper-api`.
  - Sign convention: Alpaca multi-leg `limit_price` sign must be verified against https://docs.alpaca.markets/docs/options-level-3-trading; `submit_mleg` translates `net_credit` into Alpaca's convention. State the convention found (with the doc quote) in the task report.
- Produces (in `tests/fwd_fakes.py`): `FakeBroker` implementing `Broker` in memory — settable clock, calendar, account, spot, contracts, quotes; records submitted orders; configurable fill behavior per order (`fill="full" | "none" | int`); `sleep_until` advances the clock.

- [ ] **Step 1: Write failing tests** in `tests/test_fwd_broker.py`:

```python
def test_fake_broker_satisfies_protocol():
    assert isinstance(FakeBroker(), Broker)   # Broker is @runtime_checkable

def test_fake_records_mleg_and_partial_fill():
    b = FakeBroker(); b.fill_next = 3
    oid = b.submit_mleg([Leg("X", "sell")], qty=10, net_credit=2.5, client_order_id="as-2026-12-01")
    assert b.order(oid) == OrderState("filled_partial", 3, 2.5)

def test_alpaca_sign_convention(monkeypatch):
    # builds the alpaca-py request without sending it; asserts limit_price sign for a credit
    req = alpaca_mleg_request([Leg("A", "sell"), Leg("B", "buy")], qty=1, net_credit=2.5, client_order_id="as-x")
    assert req.limit_price == EXPECTED_CREDIT_SIGN * 2.5   # constant set from the docs in Step 3
    assert req.client_order_id == "as-x" and len(req.legs) == 2

def test_alpaca_broker_refuses_non_paper(monkeypatch):
    # patch TradingClient base url to live; constructing/using AlpacaBroker.account() reports is_paper False
```

- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Implement `Broker`, dataclasses, `alpaca_mleg_request(...)` (pure request builder used by `AlpacaBroker.submit_mleg`), `AlpacaBroker`, and `FakeBroker`.
- [ ] **Step 4:** Run file + full suite — PASS.
- [ ] **Step 5:** Commit `feat(fwd): broker protocol, Alpaca paper adapter, fake broker`.

---

### Task 3: Contract selection and option math

**Files:**
- Create: `volj/fwd/contracts.py`
- Test: `tests/test_fwd_contracts.py`

**Interfaces:**
- Consumes: `Contract`, `Quote` (Task 2); `alpaca_check.bs_price`, `bs_delta`, `RATE`, `DIV_YIELD`.
- Produces:
  - `@dataclass(frozen=True) class Fly: expiry: date; k_center: float; k_call_wing: float; k_put_wing: float; short_call: str; short_put: str; long_call: str; long_put: str` with `legs(opening: bool) -> list[Leg]` (opening: sell centers, buy wings; closing reverses) and `symbols() -> list[str]`.
  - `pick_expiry(contracts: list[Contract], entry: date, n_sessions: Callable[[date, date], int], hold: int = HOLD, target_dte: int = TARGET_DTE) -> date | None` — among listed expiries with `n_sessions(entry, expiry) >= hold` (sessions strictly after entry up to and including expiry), the one nearest `entry + target_dte` days; ties → earlier.
  - `pick_fly(contracts, expiry: date, spot: float, wing_pct: float = WING_PCT) -> Fly | None` — center = `round(spot)` needs both call and put listed; call wing = listed call strike > center nearest `spot*(1+wing_pct)`; put wing = listed put strike < center nearest `spot*(1-wing_pct)`; else `None`.
  - `mid(q: Quote | None) -> float | None` — `None` if q missing, bid <= 0, ask <= 0, or ask < bid.
  - `fly_credit(fly: Fly, quotes: dict[str, Quote]) -> float | None` — short mids minus long mids; `None` if any leg mid is `None`.
  - `max_loss(fly: Fly, credit: float) -> float` — `(max(k_call_wing - k_center, k_center - k_put_wing) - credit) * 100` per fly.
  - `option_iv(price, S, K, T, kind) -> float` (brentq on `bs_price`, bounds 1e-4..5) and `fly_delta(fly, quotes, spot, today: date) -> float` — net delta in SPY shares of ONE short fly (×100), from per-leg IV at quote mid.

- [ ] **Step 1: Write failing tests** in `tests/test_fwd_contracts.py`:

```python
def test_pick_expiry_nearest_30d_with_21_sessions():
    # entry 2026-12-01; listed 12-24 (too few sessions), 12-31, 01-02, 01-16
    assert pick_expiry(cs, date(2026,12,1), n_sessions=weekday_count) == date(2026,12,31)

def test_pick_expiry_none_when_no_listing_qualifies(): ...
def test_pick_fly_strikes():
    fly = pick_fly(cs, exp, spot=680.4)
    assert (fly.k_center, fly.k_call_wing, fly.k_put_wing) == (680, 714, 646)   # 680.4*1.05=714.42, *0.95=646.38
def test_pick_fly_none_without_center_put(): ...
@pytest.mark.parametrize("q", [None, Quote(0, 1), Quote(1, 0), Quote(2, 1)])
def test_mid_rejects_bad_quotes(q): assert mid(q) is None
def test_fly_credit_and_max_loss():
    # centers mid 10 and 9, wings mid 1 and 1.5 -> credit 16.5; width 34 -> max loss (34-16.5)*100
    assert fly_credit(fly, quotes) == pytest.approx(16.5)
    assert max_loss(fly, 16.5) == pytest.approx(1750.0)
def test_fly_delta_near_zero_at_the_money():
    assert abs(fly_delta(fly, symmetric_quotes, spot=680.0, today=date(2026,12,1))) < 10
def test_fly_legs_open_close_sides():
    assert [l.side for l in fly.legs(opening=True)] == ["sell", "sell", "buy", "buy"]
    assert [l.side for l in fly.legs(opening=False)] == ["buy", "buy", "sell", "sell"]
```

- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Implement per Interfaces.
- [ ] **Step 4:** Run file + full suite — PASS.
- [ ] **Step 5:** Commit `feat(fwd): butterfly selection and option math`.

---

### Task 4: Ledger

**Files:**
- Create: `volj/fwd/ledger.py`
- Test: `tests/test_fwd_ledger.py`

**Interfaces:**
- Consumes: `Fly` (Task 3).
- Produces: `class Ledger(path: Path)` on sqlite3 (creates schema on open). Tables: `entries(book, entry_date, signal_date, weight, contracts, status, reason, UNIQUE(book, entry_date))`, `tranches(id, book, signal_date, entry_date, expiry, k_center, k_call_wing, k_put_wing, legs_json, contracts, credit, mid_at_submit, entry_order_id, exit_date, exit_debit, exit_order_id, status)`, `hedges(date, book, shares, price, order_id)`, `shadow(entry_date PRIMARY KEY, call_symbol, put_symbol, strike, expiry, call_bid, call_ask, put_bid, put_ask, spy)`, `events(date, kind, detail_json)`, `runs(date PRIMARY KEY, started_at, git_rev, status)`. Methods:
  - `record_entry(book, entry_date, signal_date, weight, contracts, status, reason=None) -> None` (status in `filled|partial|unfilled|skipped|zero`; reason one of `SKIP_REASONS` or None); `entry_exists(book, entry_date) -> bool`.
  - `add_tranche(book, signal_date, entry_date, fly: Fly, contracts: int, credit: float, mid_at_submit: float, order_id: str) -> int`; `open_tranches(book: str | None = None) -> list[Tranche]` (`Tranche` dataclass mirrors the row, with `fly: Fly`); `close_tranche(tranche_id, exit_date, debit, order_id) -> None`; `flag_tranche(tranche_id, status: str) -> None`.
  - `add_hedge(date, book, shares, price, order_id) -> None`; `hedge_shares(book) -> int` (sum).
  - `add_shadow(...)`, `add_event(date, kind, detail: dict)`, `start_run(date, git_rev) -> bool` (False if a `done` row exists for date), `finish_run(date, status)`, `last_run_date() -> date | None`.
  - `expected_positions() -> dict[str, float]` — net option qty per symbol over open tranches (short = negative) plus `"SPY"` = sum of hedge shares.

- [ ] **Step 1: Write failing tests** in `tests/test_fwd_ledger.py`:

```python
def test_entry_unique_per_book_and_day(tmp_path):
    L = Ledger(tmp_path / "l.sqlite")
    L.record_entry("har", d1, d0, 0.3, 12, "filled")
    assert L.entry_exists("har", d1) and not L.entry_exists("always_short", d1)
    with pytest.raises(sqlite3.IntegrityError): L.record_entry("har", d1, d0, 0.3, 12, "filled")

def test_tranche_lifecycle_and_expected_positions(tmp_path):
    tid = L.add_tranche("always_short", d0, d1, fly, 10, 16.5, 16.6, "o1")
    assert L.expected_positions() == {fly.short_call: -10, fly.short_put: -10, fly.long_call: 10, fly.long_put: 10, "SPY": 0}
    L.close_tranche(tid, d2, 5.0, "o2"); assert L.open_tranches() == []

def test_hedge_shares_per_book(tmp_path): ...  # +30 then -12 -> 18; other book unaffected
def test_start_run_idempotent(tmp_path):
    assert L.start_run(d1, "abc") is True; L.finish_run(d1, "done"); assert L.start_run(d1, "abc") is False
def test_ledger_persists_across_reopen(tmp_path): ...
```

- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run file + full suite — PASS.
- [ ] **Step 5:** Commit `feat(fwd): sqlite ledger`.

---

### Task 5: Daily run

**Files:**
- Create: `volj/fwd/run.py`
- Test: `tests/test_fwd_run.py`

**Interfaces:**
- Consumes: Tasks 1–4; `volj.data.fetch.fetch_spx`, `fetch_cboe` (cache dir `data/live`, `refresh=True`).
- Produces:
  - `load_live_inputs(cache_dir: Path) -> tuple[pd.Series, pd.Series]` — (SPX, VIX) fresh; never touches `data/raw`.
  - `run_day(broker: Broker, ledger: Ledger, model: HarModel, inputs: Callable[[], tuple[pd.Series, pd.Series]], out_dir: Path, git_rev: str, dry_run: bool = False, notify: Callable[[str], None] = notify_mac) -> dict` — returns the summary also written to `out_dir/runs/<date>.json`.
  - `notify_mac(msg: str) -> None` — `osascript -e 'display notification ...'`; never raises.
- Order of operations inside `run_day` (this is the algorithm; tests pin each branch):
  1. `today = broker.now().date()`; no session → summary `closed`, return (no run row). Session close ≠ 16:00 ET → record both books `skipped/early_close`, return. `now < RUN_OPEN_ET` or `now >= NO_ORDERS_AFTER_ET` → both books `skipped/late`, no orders, return.
  2. `broker.account().is_paper` false → raise `RuntimeError("refusing: not a paper account")` before any order.
  3. `ledger.start_run(today, git_rev)` False → summary `already_ran`, return.
  4. For each session strictly between `last_run_date()` and `today` → both books `skipped/missed` (signal_date = previous session of that day).
  5. Reconcile: compare `broker.positions()` with `ledger.expected_positions()` for symbols the ledger knows; differences → `events(kind="reconcile_mismatch")`; if an option the ledger holds short is gone and SPY qty differs (assignment), flag those tranches `assigned`, trade SPY back to the ledger's expected hedge, record event `assignment`. Never trade symbols the ledger doesn't hold.
  6. Exits: open tranches with `len(broker.sessions(entry_date+1day, today)) >= HOLD` → closing order (`fly.legs(opening=False)`, limit = `fly_credit` at current quotes as debit; market if today is the last session before expiry). Submitted together with entries in step 9's window.
  7. Signal: `t = previous session`; `inputs()`; HAR weight via `har_weight`; `StaleInput` → HAR `skipped/stale_input` (always-short unaffected).
  8. Contracts: `spot = broker.spy_price()`; `pick_expiry` + `pick_fly`; none → both books `skipped/no_contract`. Quotes for fly + shadow legs; write `shadow` row (ATM call/put = fly centers) even when entries are skipped; `fly_credit` None → affected books `skipped/no_quote`.
  9. Entries in order always-short, HAR: `n = AS_BASE` / `round(HAR_BASE * w)`; `n == 0` → `zero/zero_contracts`; BP guard: skip `insufficient_bp` if `options_bp - n*max_loss(fly, credit) < BP_FLOOR_FRAC * equity`. `broker.sleep_until(15:45 ET)`, submit all entry + exit orders (`client_order_id = f"{prefix}{today}-open"` / `-close-{tranche_id}`), poll every 30 s until 15:55 ET, cancel unfilled remainder. Filled qty > 0 → `add_tranche` with filled qty and fill price, entry `filled` or `partial`; 0 → `unfilled`. Unfilled exits stay open (event `exit_unfilled`).
  10. Hedge per book: target shares = `-round(sum over open tranches of contracts * fly_delta(...))`; trade `target - hedge_shares(book)` via `submit_stock` (`{prefix}{today}-hedge`), record `add_hedge` at `spot`.
  11. `finish_run(today, "done")`; write summary JSON. Any exception after step 3: `add_event("error", ...)`, `finish_run(today, "error")`, `notify(...)`, re-raise.
  - `dry_run=True`: steps 1–8 and all computations run; no `submit_*`, no ledger writes except a `runs` row with status `dry_run` and the summary JSON.

- [ ] **Step 1: Write failing tests** in `tests/test_fwd_run.py` (all on `FakeBroker` + tmp ledger + a fake `inputs`):

```python
def test_normal_day_enters_both_books_and_hedges(): ...      # AS 10 flies "as-<date>-open", HAR round(40*w)
def test_rerun_same_day_is_noop(): ...                       # second run_day -> summary "already_ran", no new orders
def test_partial_fill_records_filled_qty(): ...              # fill_next=3 -> tranche contracts 3, entry "partial"
def test_unfilled_entry_logged(): ...                        # fill "none" -> entry "unfilled", order cancelled
def test_bad_quote_skips_with_no_quote(): ...                # wing bid 0 -> no orders, shadow row exists
def test_late_run_places_no_orders(): ...                    # now 15:59 ET -> both "late", broker.orders == []
def test_early_close_day_skips(): ...                        # close 13:00 -> both "early_close"
def test_missed_days_logged(): ...                           # last run Mon, now Thu -> Tue, Wed "missed" x2 books
def test_stale_input_only_skips_har(): ...                   # inputs missing t -> HAR stale_input, AS still enters
def test_insufficient_bp_skips(): ...
def test_exit_after_21_sessions(): ...                       # closing order with opening=False sides
def test_refuses_non_paper_account(): ...                    # raises before any order
def test_reconcile_ignores_unknown_symbols(): ...            # extra "SPY261130C00950000" -> event only, no order for it
def test_assignment_flags_tranche_and_rebalances_stock(): ...
def test_dry_run_places_nothing(): ...
def test_error_notifies_and_marks_run(): ...                 # inject exception -> notify called, run status "error"
```

- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Implement `run.py` per the algorithm.
- [ ] **Step 4:** Run file + full suite — PASS.
- [ ] **Step 5:** Commit `feat(fwd): daily run (entries, exits, hedge, reconcile, shadow log)`.

---

### Task 6: Report and checkpoint verdict

**Files:**
- Create: `volj/fwd/report.py`
- Test: `tests/test_fwd_report.py`

**Interfaces:**
- Consumes: Ledger (Task 4), `Broker.daily_bars`, `volj.pnl.sharpe/max_drawdown/short_var_ladder_pnl`, `volj.gate.block_bootstrap_ci`, `volj.alpaca_check.hedged_short_straddle_pnl/vega_scale/proxy_agreement/ols_beta`.
- Produces:
  - `book_pnl(ledger, bars: dict[str, pd.Series], spy: pd.Series, book: str) -> pd.Series` — daily $ P&L: each tranche marked at daily bar closes (short fly value change × contracts × 100, from entry fill to exit fill), plus hedge P&L = shares held at prior close × SPY close change (hedges assumed at that day's close — approximation, stated in report).
  - `shadow_straddle_pnl(ledger, bars, spy) -> pd.Series` — for each shadow row: `hedged_short_straddle_pnl(...) * vega_scale(...) / HOLD`, summed (variance units; exactly as `alpaca_check.run_check`, weight 1). Entries whose bars are missing are skipped and counted.
  - `proxy_pnl(ledger, spx, vix) -> pd.Series` — `short_var_ladder_pnl` with weight 1 on the shadow rows' signal dates, cost `COST_VOLPT`, restricted to the same entries used by the shadow series.
  - `build_report(ledger, broker, spx, vix, asof: date) -> dict` — keys: `books` (per book: sharpe, max_dd, total, mean_contracts), `har_minus_as_ci` (BOOT), `exposure_matched_as` (AS P&L × HAR mean contracts / AS_BASE: sharpe, max_dd), `fidelity` (shadow vs proxy: `proxy_agreement` + beta; also fly-vs-shadow corr, reported only), `slippage` (mean fill credit − mid_at_submit, flagged approximate), `counts` (per skip reason, assignments, runs done/error), `checkpoint` (from `checkpoint_verdict`).
  - `checkpoint_verdict(report: dict, n_sessions: int, n_runs_done: int) -> dict` — `mechanics_ok = n_runs_done / n_sessions >= MECH_MIN_RUN_FRAC and fidelity.daily_corr >= MECH_MIN_CORR`; `keep_watching = har.sharpe >= as.sharpe and har.max_dd <= exposure_matched_as.max_dd`; always includes `"note": "6 months is underpowered; not proof"`.

- [ ] **Step 1: Write failing tests** in `tests/test_fwd_report.py`:

```python
def test_book_pnl_short_fly_gains_when_value_falls(): ...   # fly value 16.5 -> 10 over 2 days, 10 contracts -> +6500 total
def test_hedge_pnl_uses_prior_shares(): ...
def test_shadow_matches_run_check_formula(): ...           # one entry; equals hedged_short_straddle_pnl*vega_scale/21
def test_checkpoint_verdict_thresholds():
    assert checkpoint_verdict(rep(corr=0.71), 100, 90)["mechanics_ok"] is True
    assert checkpoint_verdict(rep(corr=0.69), 100, 90)["mechanics_ok"] is False
    assert checkpoint_verdict(rep(corr=0.9), 100, 89)["mechanics_ok"] is False
def test_keep_watching_uses_exposure_matched_drawdown(): ...
def test_report_counts_skips_by_reason(): ...
```

- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run file + full suite — PASS.
- [ ] **Step 5:** Commit `feat(fwd): report and pre-registered checkpoint verdict`.

---

### Task 7: CLI (freeze / run / report) and launchd agent

**Files:**
- Create: `scripts/fwd.py`, `scripts/fwd_launchd.py`, `docs/fwd-runbook.md`
- Test: `tests/test_fwd_cli.py`

**Interfaces:**
- Consumes: Tasks 1–6; `volj.gate.git_rev/git_dirty/REPO_ROOT/write_report`; `volj.pipeline.hash_inputs`.
- Produces:
  - `scripts/fwd.py --stage {freeze,run,report} [--out outputs/fwd] [--dry-run] [--smoke]`; `main(argv) -> None`; broker factory `make_broker()` (monkeypatched in tests).
  - `freeze`: refuse dirty tree (unless `--smoke`); refuse if `freeze.json` exists; check raw hashes equal `outputs/r02/freeze.json["raw_sha256"]`; `model = freeze_har_model(r02_ctx())`; assert `har_weight` over `outputs/r02/test_weights.parquet` dates reproduces its `"har"` column to `atol=1e-10`; write `har_model.json` and `freeze.json` = `{git_rev, dirty, config_fwd_sha256, har_model_sha256, raw_sha256, frozen_at}`.
  - `run`: refuse unless `freeze.json` exists and current `config_fwd.py` / `har_model.json` sha256 match it (git rev is logged per run, not required equal — operational fixes allowed, rules not); then `run_day(...)`.
  - `report`: `build_report` → `report.json` + `report.md` (via `write_report`).
  - `scripts/fwd_launchd.py [--install | --uninstall | --print]`: renders `~/Library/LaunchAgents/com.jepaoptions.fwd.plist` (label `com.jepaoptions.fwd`, `StartCalendarInterval` Weekday 1–5 Hour 12 Minute 40, `ProgramArguments = [<abs uv path>, "run", "--frozen", "scripts/fwd.py", "--stage", "run"]`, `WorkingDirectory` = repo root, stdout/stderr → `outputs/fwd/launchd.log`); `--install` writes it and runs `launchctl bootstrap gui/<uid> <plist>`; `--print` only prints. It also prints, never runs, the wake command `sudo pmset repeat wakeorpoweron MTWRF 12:35:00`.
  - `docs/fwd-runbook.md`: setup (new $1M paper account → keys in `.env`; freeze; `--dry-run` once; install agent; pmset), daily checks, how to read `report.md`, how to stop (`--uninstall`).

- [ ] **Step 1: Write failing tests** in `tests/test_fwd_cli.py`:

```python
def test_freeze_smoke_writes_model_and_freeze(tmp_path): ...       # --smoke, synthetic ctx; files exist; shas recorded
def test_freeze_refuses_existing(tmp_path): ...
def test_run_refuses_without_freeze(tmp_path): ...
def test_run_refuses_changed_config_sha(tmp_path, monkeypatch): ...
def test_run_dry_run_uses_fake_broker(tmp_path, monkeypatch): ...   # make_broker -> FakeBroker; no orders
def test_launchd_print_renders_plist():
    out = render_plist(uv="/x/uv", repo=Path("/r"))
    assert "<integer>12</integer>" in out and "<integer>40</integer>" in out and "com.jepaoptions.fwd" in out
```

- [ ] **Step 2:** Run — FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run file + full suite — PASS.
- [ ] **Step 5:** Commit `feat(fwd): CLI stages, launchd agent, runbook`.

---

## After the build (controller, with Max)

1. Max creates the new paper account (~$1M), puts its keys in `.env`.
2. Controller: verify the Alpaca multi-leg sign convention live — one far-from-market paper order (net credit = 3× mid), then cancel. Confirm it rests, not fills.
3. Controller: `uv run --frozen scripts/fwd.py --stage freeze` on a clean tree; merge to main first so the rev is final.
4. Next trading day ~15:40 ET: `--stage run --dry-run`; review `runs/<date>.json` with Max.
5. With Max's OK: `scripts/fwd_launchd.py --install`; Max runs the printed `pmset` line.
