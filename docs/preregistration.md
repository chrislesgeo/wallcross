# Pre-registration (DRAFT, NOT FROZEN)

Freeze this before running Exp 2 or later on test seeds: fill every section, commit, and record that commit hash in every results folder. After freezing, changes go in `docs/decisions.md` with a reason.

**Frozen at commit:** _not yet_

## 1. Success bar

- M1 beats every baseline (B1–B4) on recall at the same daily alert budget when tippers act on ≥ 3 deals.
- Realised FDR stays ≤ q with no tippers (Exp 4).
- The M1–B4 gap widens as the workload confounder grows (Exp 3).

## 2. What disproves the idea

- M1 gains nothing over B2 under realistic confounders, or
- M1's p-values are not uniform under the null (Exp 4 KS test fails).

If either happens, report it plainly. No tuning until it goes away.

## 3. Metrics

- Recall within the daily alert budget
- Precision@k
- Deals until first flag
- Realised FDR
- Whether the evidence table alone explains each flag

_TODO: exact definitions, k values, budget values, KS test level._

## 4. Seeds

- Dev seeds: _TODO_
- Test seeds: _TODO_

## 5. Settings grid

_TODO: per-experiment grid (deals tipped 1–10, ρ, `personal_on_work_email_share`, workload drop/spread, rewording, log delay, ...)._
