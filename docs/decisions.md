# Decisions

One line per choice that CLAUDE.md doesn't settle, plus any change to the pre-registered success bar (with a reason). Newest last.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-02 | Build backend: hatchling; config format: YAML via PyYAML. | Simplest standard choices; YAML matches `configs/*.yaml` in §8. |
| 2026-12-02 | Scenario configs name their base with `extends:` and are deep-merged over it. | Keeps each scenario a small diff of `default.yaml`; the merged config is what gets hashed. |
| 2026-12-02 | CI: GitHub Actions, Python 3.11, ruff + `pytest -m "not slow"`. | Lowest supported Python; slow tests run locally. |
| 2026-12-02 | Dataset: fully synthetic + fit-on-Enron / validate-on-Eu-core + generator misspecification knobs + sealed test seeds (CLAUDE.md §4 "Dataset credibility plan"). Plasmode, SEC coding and Avocado deferred. | Chris: "cheapest one closest to a credible dataset". |
| 2026-12-02 | Seeds: dev 1–999, test 1000+. | Simple numeric split that code can enforce. |
| 2026-12-02 | Personal-contact types are drawn from the Ahern mix and tippees uniformly from a tipper's contacts, so tippees follow the Ahern mix. | Simplest way to hit the stated mix. |
| 2026-12-02 | Workload multiplies all of a person's non-deal email (work ties + personal) while exposed; concurrent deals take the largest drop. Deal-work traffic (team, working group, wall-crossed) is separate streams with no workload. | Matches "outside email falls"; keeps deal traffic from being double-counted. |
| 2026-12-02 | Fitted Enron pair rates count cc appearances, so streams that get extra recipients have their spontaneous rate divided by mean recipients per message. | Keeps simulated pair volumes on the fitted scale. |
| 2026-12-02 | Hawkes fit: pooled exponential kernel, per-pair baseline profiled as (1-a)n/T, hour-of-week-modulated; up to 400 pairs with ≥30 messages. | Cheap and stable; per-pair kernels are a Milestone 5 (M3) concern. |
| 2026-12-02 | Gate 1 compares log(degree / median) (shape, not institution size) and log within-pair gaps; threshold `realism.ks_max: 0.2` is a starting value, reported either way. | Enron (executive ego networks), Eu-core and the sim differ in scale by construction. |
| 2026-12-02 | `tippers.share_of_insiders` is a share of private-side staff, at least 1 tipper when > 0. | Tippers in v0 are deal-team members. |
| 2026-12-02 | Observable `contacts` table holds only address and domain (finance / webmail); relationship type is truth. | A bank sees domains, not relationships. |
| 2026-12-02 | Added matplotlib for realism-gate plots. | Gate 1 requires plots. |
| 2026-12-02 | Background timing: three-timescale exponential Hawkes (threads ~6 min, follow-ups ~2 h, next-day ~1 day) plus on/off activity episodes for work ties (fitted: 90-day episodes, 10% duty) by simulation-based grid search on Enron within-pair gaps. Eu-core is never used in fitting. | A single-kernel Hawkes failed gate 1 on inter-email times (sim median gap 16 days vs Enron 2 days); Enron work ties are project-shaped. |
| 2026-12-02 | Episodes apply to work ties only; personal ties stay steady (Hawkes only). | Close personal ties are steady; dormant tipper-tippee channels would silently remove B1. |
| 2026-12-02 | Work-tie rates are scaled so the median person's summed tie rate equals Enron mailbox owners' median daily internal volume (1.7/day) × `background.rate_scale`. | Pair rates alone left work email at 0.14/person/day and 75% of mail personal. Enron's volume is low for a banker; that is the conservative direction for detection. |
| 2026-12-02 | Gate 1 stays absolute: every KS ≤ 0.2 against Enron and against Eu-core. Not relaxed to a real-vs-real relative threshold. Milestone 1 stays open until it passes. | Chris: "let's not loosen our rules". |
| 2026-12-02 | Eu-core has been looked at 4 times during simulator development (gate runs). Fixes must be justified by Enron alone; each further Eu-core look is counted here. | Repeated looks partly use up a held-out set; counting them keeps the claim honest. |
| 2026-12-02 | Work volume now comes from the number of ties, not inflated rates: `org.work_degree_median: auto` = Enron owner volume / Enron mean pair rate (about 200 ties). Per-pair rates stay as fitted. | Inflating rates on 30 ties narrowed the gap distribution vs Enron (too few quick replies and long silences). Diagnosed against Enron only. |
| 2026-12-02 | Episode fit now runs the full simulator (ties, cc's, recipients, volume; no deals) per grid point and scores staff-to-staff gaps against Enron. | The earlier fit simulated bare pairs, so fit and generator disagreed. |
| 2026-12-02 | Third reference corpus: KONECT manufacturing-company emails (Michalski et al. 2011, 167 staff, 2010). SEALED: opened only by `realism --final`; every held-out look is logged to `docs/heldout_looks.md` automatically. Dev checks use `--no-heldout`. | Eu-core has been looked at 4 times; an untouched corpus keeps the final realism claim clean. |
| 2026-12-02 | `work_degree_median: auto` gives degree shape priority: the median is capped so the Enron-shaped degree tail (99th pct) fits in half the bank, and remaining volume comes from a uniform pair-rate multiplier (1,500 staff: median 127 ties, rates × 1.59). Small pools spill unfilled tie picks to the next category. | Enron volume at Enron pair rates needs ~200 ties; Enron's degree spread then exceeds a 1,500-person bank, and the cap truncated the tail (degree KS vs Enron 0.22). |
| 2026-12-02 | Episode refit through the full simulator: 7-day active episodes, 3% duty (KS 0.069 vs Enron). Grid ridge runs toward short/rare bursts; stopped at the 7-day edge rather than chasing it. | Enron work ties are mostly rare bursts (half of Enron pairs exchange one message). |
