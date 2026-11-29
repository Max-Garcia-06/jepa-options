---
type: results-report
date: 2026-11-29
experiment_line: raw-vrp
round: 2
status: final (one-shot test look taken)
spec: docs/superpowers/specs/2026-11-27-r02-raw-vrp-design.md
code_rev: 8901bb5 (clean tree; freeze and test both at this rev)
config: volj/config_r02.py sha256 b9d1f03fa1cd3d1bf01344c683f4fa7206c98342a5430a6e463369c0eec08f5e
artifacts: outputs/r02/{freeze.json, test_look.lock, test_gate.{json,md}, test_{weights,pnl,pnl_sens}.parquet, alpaca_check.json} (gitignored)
---

# Raw-feature VRP timing / Round 2 / Findings / 2026-11-29

## 1. Bottom line

**R1 failed the pre-registered test gate.** Top-level `pass = false`; `g2.strategy_pass = false`; `g3.pass = false`. The lead from round 1 is closed. The 2021-01-04 → 2026-11-20 window is now spent: no strategy chosen after seeing these numbers can claim evidence from it.

- R1's test Sharpe was 0.97. Every comparator did better: always-short 1.05, term-structure 1.06, HAR 1.24.
- R1 lost money in the 2022 stress window while always-short made money there.
- Round 1's val Sharpe of 1.00 for this model did not translate into an edge. Over 2021–2026 it mostly bought low exposure (mean weight 0.17), which cost return in a period when short vol paid.

## 2. What was tested (frozen 2026-11-27, before any test computation)

- **R1:** core features, last-day row at signal date t, `StandardScaler` + `Ridge(alpha=1000)`, VRP target at 1.0 vol-pt cost, fit on train ∪ val (2008–2020), position `s1_weights` with train VRP std, clipped to [0, 2].
- **P&L:** laddered short 30-day variance-swap approximation, 1.0 vol-pt cost, window 2021-01-04 → 2026-11-20 (1,479 days).
- **Freeze check:** refit on train only reproduced round 1's val P&L exactly (max abs diff 0.0, Sharpe 0.998). All 7 raw-file sha256 hashes matched round 1.
- **Gate:** G2 = R1 Sharpe strictly above each comparator, and R1 max drawdown ≤ always-short. G3 = R1 loss ≤ always-short loss in 2022-01-03 → 2022-10-14 and 2025-04-01 → 2025-04-30. Single hypothesis, no multiple-comparison correction.

## 3. Gate result (cost 1.0)

| | R1 | always short | term structure | HAR |
|---|---|---|---|---|
| Sharpe | **0.966** | 1.054 | 1.055 | 1.242 |
| R1 beats? | | ✗ | ✗ | ✗ |
| max drawdown | 0.032 | 0.213 | 0.170 | 0.019 |
| total P&L | 0.122 | 0.574 | 0.519 | 0.119 |

- **G2 ✗.** The drawdown condition held (0.032 ≤ 0.213), but R1 lost on Sharpe to all three comparators.

| G3 stress window | R1 loss | always-short loss | pass |
|---|---|---|---|
| 2022-01-03 → 2022-10-14 | +0.0087 | −0.0122 (a gain) | ✗ |
| 2025-04-01 → 2025-04-30 | −0.0001 (a gain) | +0.1304 | ✓ |

- **G3 ✗.** R1 sidestepped the April 2025 crash almost entirely, but lost in 2022 while always-short made money.

## 4. Report-only metrics (all fixed in the spec before the test)

- **Bootstrap CI of mean daily P&L, R1 − always-short** (21-day blocks, 2000 reps, seed 12345, 95%): **[−0.00051, −0.00003]**. The CI excludes zero on the negative side, so R1 earned significantly less per day than always-short.
- **Exposure:** mean weight 0.167, median 0.134, zero weight on 27.5% of days.
- **Exposure-matched always-short** (scaled to 0.167): Sharpe 1.054 (scaling doesn't change Sharpe), max drawdown 0.036, stress losses −0.0020 (2022) and +0.0218 (Apr 2025). Against this fairer benchmark, R1 is worse on Sharpe and in 2022, slightly better on drawdown, and better in April 2025.
- **Per-year Sharpe:**

  | | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
  |---|---|---|---|---|---|---|
  | R1 | 2.15 | −0.16 | 3.78 | 0.14 | 2.57 | 1.89 |
  | always short | 2.52 | 0.33 | 3.43 | 0.79 | 0.06 | 2.23 |
  | term structure | 2.49 | 0.18 | 3.43 | 0.64 | −0.01 | 2.15 |
  | HAR | 1.89 | 1.36 | 2.69 | 3.13 | 0.58 | 1.68 |

  R1 beat always-short only in 2023 and 2025, and 2025 came from avoiding April.

- **Cost sensitivity at 2.0 vol pt:**
  - R1 Sharpe 0.63, vs always-short 0.60, term-structure 0.58 and HAR 0.96. R1 still loses to HAR, so G2 fails.
  - G3 passes at this cost, because always-short also loses in 2022 at the higher cost.
  - `pass = false`. Bootstrap CI [−0.00038, +0.00011] includes zero.
- **Alpaca real-option check** of R1's weights (post-lock): ~30-DTE ATM SPY straddles, delta-hedged daily, 2024-02-01 → 2026-10-21.

  | daily corr | cumulative sign agrees | beta | entries used / skipped | days |
  |---|---|---|---|---|
  | 0.857 | yes | 0.60 | 252 / 141 | 540 |

  The approximation tracks real option P&L well, as in round 1 (0.82 / 0.54). The verdict does not depend on approximation error. Coverage caveat: 36% of entries were skipped for missing or stale option bars.

## 5. What the numbers say

1. **Validation flattered R1 through its period.** In 2017–2020, always-short lost money (Feb 2018, Mar 2020), so a model that mostly stayed out looked brilliant. In 2021–2026, short vol paid well (always-short Sharpe 1.05), and staying out cost return.
2. **The timing signal is not reliable.** R1 avoided April 2025 but was wrong-footed through 2022, and was below always-short in 4 of 6 years.
3. **HAR was the strongest comparator** (Sharpe 1.24, max drawdown 0.019, positive every year). That is an observation about a comparator, not a validated result. HAR was not the hypothesis, and this window is now spent, so it cannot serve as evidence for HAR either.

## 6. Disclosures

- **Test-period data exposure before the lock:** during the final code review, a reviewer printed 3 raw VIX rows dated 2026-11-18 → 2026-11-20 while inspecting the data files. No computation used them, and R1 was fully frozen in `config_r02.py` before that. The effect on the verdict is nil, but I'm recording it.
- **The round-1 `--stage cost-sens` was dropped (Ruling 3).** The round-1 cost-sensitivity block turned out to be populated all along. The "empty block" was my analysis script's error, corrected in the round-1 report. No new stage was needed.
- **Round-1 fixes in this branch** (for future JEPA rounds; round-1 defaults reproduce exactly): S3 τ chosen from quantiles of predicted probabilities; wider ridge and logistic grids with edge warnings; a lock variant gated on `freeze.json`; Alpaca `--lock-dir`.

## 7. Integrity hashes (sha256)

| file | sha256 |
|---|---|
| test_gate.json | 551c249db55efbe3ebc8736d2f940774c1682aafe5d8367aafbd1ec12967b402 |
| test_pnl.parquet | 02443feab70d50de02fcc1039c63fb0680b6ea810df7dde0a6613f8eb460d403 |
| test_weights.parquet | 6e0b3f481cbf75881cefa5d25b3e1461bc802b60a1554fabfb15bf2937dcf33b |
| test_look.lock | 9c55448f690379253438420de25febe73f7bfbb86c15a806bd273e50e452dba8 |
| alpaca_check.json | 5d2c288116ed4266f7d9ea2b3c8f9e2d500e8da3e57482325ae7785f93a5e8de |

Lock contents: `{"timestamp": "2026-11-29T23:36:01.773606+00:00", "git_rev": "8901bb50cdb5b22a371dcceefa57e5899f420615"}`

## 8. Recommendation

1. **Do not paper-trade R1.** It failed its one look. There is no Tier 3 recommendation.
2. **Historical index-vol data is used up for new hypotheses.** Both the val and test windows have been seen. Any further daily index-vol idea, HAR included, needs data the research hasn't touched. In practice that means either:
   - **Forward paper trading as the test.** Pre-register a rule now, then let Alpaca paper trading accumulate genuinely unseen days. This is slow: months for a meaningful sample. It is the only clean option on this data.
   - **New data.** The implied-vol surface (WRDS/OptionMetrics, or bought data) or single-stock earnings vol. Both have untouched history and a richer input, where JEPA might add something. The round-1 gate and the round-2 fixes carry over.
3. **Three negatives so far** (ca-jepa, round 1 JEPA, round 2 raw VRP timing). Simple index-level vol timing doesn't beat just being short vol in this sample. A future round should start from a different information source, not a different model on the same inputs.
