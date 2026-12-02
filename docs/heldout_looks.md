# Held-out looks

Every realism-gate run that compares against a held-out corpus appends a line here automatically (`wallcross.eval.realism`). Commit this file. Development checks use `--no-heldout` and are not looks. The manufacturing corpus is sealed: it is opened only with `--final`.

| Date (UTC) | Corpus | Run | Git commit | KS degree | KS gap |
|---|---|---|---|---|---|
| 2026-12-02 | eucore | 934f712191-s1 (single-kernel Hawkes) | - | 0.1747 | 0.4425 |
| 2026-12-02 | eucore | 934f712191-s1 (two-kernel + volume) | - | 0.18 | 0.4516 |
| 2026-12-02 | eucore | 934f712191-s1 (three-kernel + episodes) | - | 0.1878 | 0.3549 |
| 2026-12-02 | eucore | 934f712191-s1 (recent-correspondent cc) | - | 0.1822 | 0.2209 |
| 2026-12-02 07:41 | eucore | 9fafd2aaa1-s1 | 0eb582ee | 0.2218 | 0.243 |
