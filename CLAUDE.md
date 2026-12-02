# CLAUDE.md: wallcross

**wallcross** (working name) is a research prototype that detects insider-trading tip-offs in investment-bank email. It uses the control room's wall-crossing records as dated quasi-experiments. Everything runs on a simulated bank. **No real data ever enters this repo.**

The design doc is the human source of truth, but it is private and you can't read it: https://claude.ai/artifact/HAmsJTbhnMATH3XgfjMA15. Its "Original approach" tab holds the method and simulator; its "Rationale" tab holds the assumptions, evidence, credibility argument and novelty. This file mirrors both. If they disagree, or something here is ambiguous in a way that changes what an experiment can show, ask Chris.

## Status

Milestone 0 done. **Milestone 1 (Simulator v0) is built but not signed off.** The simulator runs end to end (1,500 staff, 3 years, ~1.6M emails, ~460 deals in ~35 s) and is byte-deterministic per config + seed. Background timing is fitted to Enron (three-timescale Hawkes + 90-day work-tie episodes + volume calibration; see `docs/decisions.md`). Realism, seed 1: gate 2 passes (3.0 deals/banker/year; tippers tip a median of 4 deals). Gate 1: degree shape KS 0.08 vs Enron and 0.18 vs held-out Eu-core; inter-email time KS 0.14 vs Enron and **0.22 vs Eu-core (threshold 0.2)**. Enron and Eu-core are 0.17-0.19 apart from each other. Gate 1 stays absolute at 0.2 (decided 2026-12-02), so **Milestone 1 is open until inter-email time vs Eu-core passes**. Fixes must be justified against Enron only; Eu-core looks are counted in `docs/decisions.md`. Gate 3 waits for deal content (Milestone 4).

---

## 1. What we are doing

The goal is to catch tips in a bank's email as two kinds of flag:

- **single leaking messages**, scored by Part 2;
- **relationships that behave suspiciously over time**, scored by Part 1.

How the two parts work:

- **Part 1** compares each insider's contact with each person before and after they are cleared onto a deal. It subtracts the change seen in their deal teammates' outside contact over the same weeks. It pools the result across deals, and flags pairs with a controlled false discovery rate.
- **Part 2** traces each deal's content through time-ordered email, starting from the cleared set. It scores messages that carry that content to people who were not cleared, and lists likely hidden insiders. Part 1 then uses that list as a better exposure measure.

Scope: email only, one bank, control-room records available. Trades, chat and voice are out of scope.

## 2. Assumptions, and how the code tests them

Treat every assumption as something to test, not something to trust. Each one maps to a setting you can vary or an experiment. Four are untested and are the most likely failure points: **B4, B2, C1 and B5**. Milestones 2–3 exist to test them before any graph learning.

| ID | Assumption | Setting / experiment that tests it |
|---|---|---|
| A1 | Compliance may analyse work email | Legal; not testable in code |
| A2 | Wall-crossing times are logged precisely | `records.crossing_time_resolution` (hour/day), `records.log_delay_days`; Exp 8 |
| A3 | Working-group (outside party) lists exist | `records.working_group_missing_share`; Exp 8 |
| A4 | Deal content in email is recognisable | `content.real_target_name_share`, `content.rewording`; Exp 6 |
| B1 | Tips go along a few strong personal ties | `tippers.tippees_per_tipper` (1–2); tippee drawn from personal contacts; relay behaviour |
| B2 | Serious tippers repeat across deals | `tippers.p_tip`, deals tipped 1–10; Exp 1 sets the minimum |
| B3 | Tipping moves recorded contact, up or down | `tippers.rho` (>1 lights up, <1 goes dark); Exp 1, 5; ρ=1 adversary in Exp 7 |
| **B4** | Enough personal contact runs through work email | `org.personal_on_work_email_share`; sweep it toward 0 inside Exp 1 and report where Part 1 breaks |
| B5 | Teammates share the insider's workload shock | `workload.mean_drop`, `workload.spread`; Exp 3; compare teammate vs same-desk vs sector-matched controls |
| B6 | Innocent contact changes don't line up with deal windows | `lookalikes.*`; Exp 3, 4 |
| **C1** | With no tipping, real windows are exchangeable with random unexposed windows | Exp 4 (p-values must be uniform). Fallback: `part1.permutation.match_season: true` |
| C2 | False discovery rate is the right error to control | Also report results at a fixed daily alert budget |
| C3 | The FDR guarantee holds when pairs share an insider | Exp 4 realised FDR; `fdr.method: bh` → `by` if it inflates |
| D1 | The simulated bank is realistic enough | Realism gates (below) |
| D2 | The simulator doesn't hand us the answer | Gate: if B1 or a keyword baseline is near perfect, the simulator is too easy; adversary Exp 7 |
| D3 | Results carry over to other bank shapes | Sweep `org.headcount`, `deals.per_year`, `deals.team_size` |

---

## 3. The method

### Definitions

- **Exposure** `E_i^d(t) = 1` from the moment person `i` joins deal `d`'s team or is wall-crossed onto it, until `d` is announced or dropped. Otherwise it is 0.
- **Outside contact** is email between `i` and someone who is neither a teammate on `d` nor on `d`'s working-group list. Client and lawyer traffic is therefore excluded by construction.
- `c_ij` is the daily email rate between `i` and `j` in both directions. Each to, cc or bcc recipient counts as one edge.
- **Cleared set** `A_d(t)` is the deal team, wall-crossed staff and the working group at time `t`.

### Part 1: how relationships respond to deal access (method M1)

1. **Windows.** The in-window is the exposure window. The pre-window has the same length and ends at the wall-crossing, skipping time spent exposed to other deals.
2. **Effect per pair, per deal.** `C_k` is teammate `k`'s outside-contact rate, `T_d` is the deal team, and `α` is a smoothing constant set in config.
   ```
   Δ_ij^d = log((c_ij_in + α)/(c_ij_pre + α))
            − mean over k in T_d \ {i} of log((C_k_in + α)/(C_k_pre + α))
   ```
3. **Pool.** `S_ij` is the mean of Δ over `i`'s deals. Consistency is the share of deals where Δ has the same sign as `S_ij`.
4. **Significance.**
   - Shift each of `i`'s windows to random unexposed times, keeping their lengths. Recompute Δ, both terms, on the shifted windows, then recompute `S_ij`. Repeat B times.
   - p-value = `(1 + #{|S_perm| ≥ |S_obs|}) / (1 + B)`. Never 0.
   - Apply BH across all scored pairs at level q, or BY if `fdr.method: by`.
5. **Direction.** S > 0 means the relationship lights up; S < 0 means it goes dark. Weight going dark up when the remaining messages contain channel-switch cues ("call me", a personal number).
6. **Fallbacks.**
   - Teams of 3 or fewer: control with same-desk staff who are not on the deal.
   - Also support sector-matched controls.
   - Above-the-wall staff: use Part 2's scores, not windows.
7. **Output per pair:** score, p, q, direction, deals reacted in, and per-window counts set against teammates. The last item must be readable by a person.
8. **Privacy scope:** score only pairs that involve an exposed insider.

**M3, the point-process version.** Build it only after M1 passes Exp 4.
```
λ_ij(t) = μ_ij · exp(β_ij E_i(t) + γ W_T(i)(t)) + Σ_{t_k<t} a·exp(−ω(t − t_k))
β_ij ~ N(β_type, τ²), type ∈ {colleague, personal contact, other bank, relative}
```

### Part 2: tracing deal content

1. **Fingerprint.**
   - Each deal gets embeddings of its team's emails, refreshed over time, plus an entity list: code name, target, ticker and figures.
   - A calibrated model gives `s_d(e) ∈ [0,1]` for every email.
   - Calibrate on dev seeds only.
2. **Propagation**, over emails in time order. The cleared set starts at `K_d = 1`.
   ```
   K_d(v,t) = max(K_d(v,t⁻), K_d(u,t) · s_d(e))
   ```
   Labels stop mattering once the deal is announced or dropped.
3. **Leak score.** Boost it when the recipient is the sender's own webmail, or when the real target name appears in place of the code name.
   ```
   L(e) = max over live d of max over recipients v ∉ A_d(t) of K_d(u,t) · s_d(e)
   ```
4. **Hidden insiders.** People with `K_d` above a threshold who are not in `A_d` go to an insider list. That list also becomes soft exposure for Part 1: `E_i(t) = max_d K_d(i,t)`. That variant is method M2.

### Methods compared

| ID | Method | Purpose |
|---|---|---|
| B1 | List matching: code name or target sent to someone not cleared | What vendors do |
| B2 | Per-pair volume z-score + MIDAS, no exposure input | Generic anomaly detection |
| B3 | TGN link anomaly, no exposure input; also run EdgeBank as a sanity check | Modern graph learning |
| B4 | M1 without the teammate control | Isolates the key idea: any gain over B4 belongs to the control |
| M1 | Part 1 in full | Core method |
| M2 | M1 with Part 2 exposure | Adds hidden insiders |
| M3 | Point-process version with shared prior | Graph-model version |

---

## 4. Simulator

There is no public data that links bank email, wall-crossings and tips, so we build a simulated bank with full ground truth. Every range below is a starting value to sweep, not a fact.

- **Organisation.** 1,000–2,000 staff:
  - private side: M&A, ECM, DCM, leveraged finance;
  - public side: sales, trading, research;
  - above the wall: control room, credit committee, IT.

  Each person has 5–40 personal outside contacts: family, friends, and people at other banks and funds. Settings: headcount, contacts per person, share of contacts in finance, `personal_on_work_email_share`.
- **Background email.** Bursty pairwise email with weekly and seasonal cycles. Per-pair timing comes from point-process fits to the CMU Enron corpus. Simulate by thinning in our own code.
- **Deals.**
  - Deals arrive at random. Each has a sector and runs mandate → diligence → signing → announcement, or is dropped.
  - Staffing is by sector, which creates the confounder: friendships and deals overlap.
  - Public-side and committee staff are wall-crossed mid-deal.
  - Committee emails reach some uncleared people, who become hidden insiders. This is the route in the Goel case.
- **Workload.** During a window, each team member's outside email falls by an amount specific to that person.
- **Deal content.** Templates first; a local open-weights LLM adds variety in Milestone 4. Never call a paid API inside the simulator loop.
- **Tippers.**
  - A small share of insiders, each with 1–2 tippees.
  - Tippee relationship mix starts from Ahern 2017: family 22.6%, friends 35.1%, business associates 34.7%. Categories overlap, so normalise.
  - They tip on each deal with probability `p`.
  - Four behaviours:
    - lights up: rate × ρ;
    - goes dark: ρ < 1, plus "call me" cues;
    - direct leak: one reworded email to the tippee or to the tipper's own webmail;
    - relay: the tippee forwards to someone else inside the bank.
- **Innocent look-alikes.** Life events, job hunts (recruiters and other banks), a friend who is a client of another desk, same-sector friendships that rise with sector activity, holidays and leave.
- **Messy records.** Late wall-crossing logs (detectors see `logged_ts`; truth keeps the real time) and missing working-group entries.
- **Ground truth.** Tipper pairs, the deals they tipped on, leak emails, and true insider sets against the official lists.

**Dataset credibility plan** (decided 2026-12-02: cheapest credible option). Fully synthetic bank, plus:

- **Fit on one corpus, validate on two others.** Background timing is fitted to Enron only. The realism gates compare against SNAP email-Eu-core-temporal (held out, used during development; every look is logged in `docs/heldout_looks.md`) and, once, at sign-off, the KONECT manufacturing-company emails (**sealed**: opened only by `python -m wallcross.eval.realism --final`). Development checks use `--no-heldout`. Only aggregate fitted statistics are committed (`configs/fits/`); raw corpora stay in `data/raw/`.
- **The generator is not the detector's model.** Bursty self-exciting background (not Poisson counts), workload drop that varies by seniority (strains B5), and `tippers.effect_form: burst` as an alternative to the clean rate × ρ multiplier. Report results under both.
- **Adversarial null ladder** (Milestone 3). Exp 4 is reported at several look-alike difficulty levels, including look-alikes timed with sector deal activity, not at one easy setting.
- **Sealed test seeds.** Dev seeds 1–999, test seeds 1000+. Experiments refuse test seeds until `docs/preregistration.md` records a frozen commit.
- **Not now:** Enron plasmode (conflicts with "synthetic only"; needs Chris's call), coding SEC merger proxies and enforcement cases, Avocado (LDC licence). These are the upgrades if reviewers push.

**Realism gates.** These must pass before any experiment counts:

1. The simulated network's degree distribution and inter-email time distribution are close to Enron's. Report KS statistics and plots.
2. Deals per banker per year look plausible. Serial cases ran 6–12 deals per tipper (Goel, Jung).
3. B1 or a plain keyword baseline is not near perfect. If it is, make the look-alikes harder.

## 5. Experiments and pre-registration

1. **Power.** Recall of tipper pairs against deals tipped (1–10) × ρ × `personal_on_work_email_share`, at a fixed daily alert budget.
2. **Head-to-head.** Precision@k and recall within the budget, for every method.
3. **Confounder stress.** Raise the workload drop and spread, and the same-sector friendships. B4 should collapse while M1 holds.
4. **Null calibration.** No tippers: p-values must be uniform (KS test) and realised FDR ≤ q, averaged over seeds. **This experiment gates everything else.**
5. **Going dark.** Tippers who tip only off email.
6. **Part 2 alone.** Hidden-insider recovery against true insider sets; leak detection compared with B1 as rewording and hops increase.
7. **Adversary.** A tipper who keeps contact flat (ρ = 1). Expected to fail. Report it.
8. **Messy records.** Late logs and missing working-group entries; accuracy lost per day of delay.

**Metrics:** recall within the budget, precision@k, deals until the first flag, realised FDR, and whether the evidence table alone explains each flag.

**Success bar:**

- M1 beats every baseline on recall at the same budget when tippers act on 3 or more deals.
- Realised FDR stays on target with no tippers.
- The M1–B4 gap widens as the workload confounder grows.

**What disproves the idea:** M1 gains nothing over B2 under realistic confounders, or its p-values are not uniform under the null. If so, say it plainly. Do not tune until the problem goes away.

**Pre-registration rule.** Before running Exp 2 or later on test seeds:

1. Write `docs/preregistration.md` with the success bar, the disproof conditions, the metrics, the seed lists and the settings grid.
2. Commit it.
3. Record that commit hash in every results folder.

After that, changes to the bar go in `docs/decisions.md` with a reason. Never change the bar silently.

## 6. Canonical sources: implement to match these

| Component | Source |
|---|---|
| Before/after framing | MacKinlay, *Event studies in economics and finance*, JEL 1997 |
| Teammate control | Card & Krueger, AER 1994 (difference-in-differences) |
| Permutation p-values | Ernst, *Permutation methods: a basis for exact inference*, Stat. Sci. 2004; add-one p-value per Phipson & Smyth 2010 |
| FDR | Benjamini & Hochberg, JRSS-B 1995; Benjamini & Yekutieli, Ann. Stat. 2001 |
| M3 | Fox et al., self-exciting point processes for email, JASA 2016 |
| Part 2 framing | TaintDroid (Enck et al., OSDI 2010); UNICORN (Han et al., NDSS 2020) |
| B2 | MIDAS (Bhatia et al., AAAI 2020) |
| B3 and how to evaluate it | TGN (Rossi et al., 2020); Poursafaei et al., NeurIPS D&B 2022: EdgeBank baseline, historical and inductive negative sampling |
| Synthetic evaluation precedent | Glasser & Lindauer, CERT insider threat data, IEEE SPW 2013; Altman et al., synthetic AML, NeurIPS D&B 2023 |
| Enron corpus | Klimt & Yang, ECML 2004; https://www.cs.cmu.edu/~enron/ |
| Tipping behaviour defaults | Ahern, *Information networks: evidence from illegal insider trading tips*, JFE 2017 |

---

## 7. Milestones

- [x] **0. Scaffold.** Repo layout, `pyproject.toml`, CI running ruff and fast tests, an empty `docs/decisions.md`, and a `docs/preregistration.md` skeleton.
- [ ] **1. Simulator v0.** Organisation, Enron-fitted background email, sector-staffed deals with workload, light-up tippers only, and ground truth written separately. *Done when:* the realism gates pass, and the same config and seed give byte-identical output.
- [ ] **2. M1 + B2 + B4.** Run Exp 1 (including the B4 sweep), Exp 3 and Exp 4. *Done when:* Exp 4 passes, B4 degrades in Exp 3 while M1 holds, and the power curves are plotted. **If Exp 4 fails, stop and fix C1 (season-matched shifts, or BY) before anything else.**
- [ ] **3. Harder simulator.** Going dark with cues, look-alikes, messy records. Run Exp 5 and 8. Re-run Exp 4, which must still pass.
- [ ] **4. Part 2 + B1.** Templated deal text, then LLM-written and reworded text. Run Exp 6 and M2. Freeze the pre-registration before this milestone's test-seed runs.
- [ ] **5. M3, then B3 with EdgeBank.** Run Exp 2 and Exp 7.
- [ ] **6. Write-up.** Method, the open-sourced simulator and results. Replay Goel's public timeline in the simulator. Take it to Yogesh, then to peer review (for example ACM ICAIF).

## 8. Repo layout

```
configs/            default.yaml, scenarios/*.yaml   (every run = config + seed)
src/wallcross/
  sim/              org, background (thinning), deals, workload, content, tippers,
                    lookalikes, records, run.py  → data/sim/<run_id>/
  io/               schemas + parquet read/write
  detect/
    part1/          windows, effect, pool, permute, fdr, direction, pointprocess
    part2/          fingerprint, score, propagate, leak, insiders
    baselines/      b1_list, b2_volume_midas, b3_tgn (+ edgebank), b4_no_control
  eval/             metrics, realism, experiments/exp1..exp8, plots
tests/
docs/               preregistration.md, decisions.md
data/  results/     gitignored
```

Storage is one parquet table per entity: people, contacts, emails, email_recipients (email_id, recipient, kind), deals, deal_team, wall_crossings, working_group and lists. Ground truth goes to `data/sim/<run_id>/truth/`. Each results folder records the config, its hash, the seed, the git commit and the pre-registration commit.

## 9. Stack

- Python 3.11+, `pyproject.toml`, pytest, ruff.
- numpy, scipy, pandas with pyarrow, networkx.
- statsmodels for BH and BY; cross-check against our own implementation in a test.
- sentence-transformers, from Milestone 4.
- A local open-weights LLM, from Milestone 4.
- PyTorch Geometric for TGN, Milestone 5 only.
- For M3's prior, pick one of PyMC, NumPyro or Stan when you get there, and log the choice.
- Enron: a script fetches the corpus into `data/raw/`, which is gitignored. Never commit it.

## 10. Rules

- **Synthetic only.** No real bank data, employee names or email. Real case names (Goel, Jung, Gupta) appear only in docs and comments.
- **Detectors never see ground truth.**
  - Nothing in `detect/` may read `truth/` or import from `sim/`. Enforce this with a test.
  - Detectors see `logged_ts`, never the true crossing time.
- **Seeds:**
  - Dev and test seeds are separate.
  - Tune thresholds and calibrate `s_d` on dev seeds only.
  - Report on test seeds only.
- **Simplest version first.** Counts before point processes, and point processes before GNNs. Add no dependency a milestone doesn't need.
- **Honest framing.**
  - Call the design "quasi-experimental", never "causal".
  - Report failures (Exp 7) the same way as wins.
  - Don't claim novelty in code or docs.
- **Undecided choices.** When this file doesn't settle something, pick the simplest reasonable option, write one line in `docs/decisions.md`, and keep going. Ask Chris only when the choice changes what an experiment can show.
- **Readable code.** Keep the Part 1 maths in plain numpy and pandas so a reviewer can check it line by line against §3. Keep functions small and typed.

## 11. Tests to keep green

- **Determinism:** the same config and seed give identical output hashes.
- **Truth isolation:** described under Rules.
- **Windows:** the pre-window skips other exposure; the in-window ends at announce or drop.
- **Effect:** Δ matches a hand-computed example, including the teammate term.
- **Pooling:** sign and consistency are correct on toy data.
- **p-values:** never 0, and uniform on a tiny exchangeable toy example.
- **FDR:** our BH and BY match statsmodels.
- **Propagation:** K is monotone, stops after announcement, and is 1 for the cleared set at the start.
- **Leak score:** L(e) = 0 when every recipient is cleared.
- **Null calibration** (`@pytest.mark.slow`): a small no-tipper scenario gives uniform p-values.

## 12. Commands

Setup: `uv venv -p 3.12 .venv && uv pip install -p .venv -e ".[dev]"`, then activate `.venv` (the system `python` is 2.7). Update these as they change.

```
pytest -m "not slow"
pytest -m slow
ruff check . && ruff format --check .
python -m wallcross.sim.reference --fetch --parse     # Enron + Eu-core into data/raw/ (~450 MB, ~3 min parse)
python -m wallcross.sim.fit                           # -> configs/fits/enron_background.json (committed; aggregates only)
python -m wallcross.sim.run --config configs/default.yaml --seed 1
python -m wallcross.eval.realism --run data/sim/<run_id>   # -> results/realism/<run_id>/
python -m wallcross.eval.run --exp 4 --config configs/scenarios/null.yaml   # Milestone 2
```

## 13. Open questions for Yogesh → settings to sweep until answered

1. Are wall-crossings logged to the hour or only by date? → `records.crossing_time_resolution` (A2)
2. How much personal email goes through work accounts? → `org.personal_on_work_email_share` (B4, the biggest risk)
3. Are working-group lists machine-readable? → `records.working_group_missing_share` (A3)
4. Would a relationship-level score pass legal and HR review? No setting. It affects the write-up: identities stay masked until escalation, and the method needs a DPDP/GDPR review.
