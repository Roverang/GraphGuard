# Decisions

Status is **Accepted**, **Proposed** (needs approval) or **Resolved** (no longer applies).

| ID | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D-001 | 2026-12-29 | Use Elliptic as the primary dataset | Real, native graph, time-ordered, clear licence, official download works | Accepted |
| D-002 | 2026-12-29 | Baseline uses the 18 documented transaction features; parent statistics are a separate experiment | Šafář et al. could not identify f4, f8 and f16; parent statistics are already graph features. Replaces the Phase 00 proposal | Accepted |
| D-003 | 2026-12-29 | Use IEEE-CIS as a conditional fallback, subject to licence and graph feasibility | DGraph-Fin's official host is offline; PaySim is simulated; Elliptic++ has no stated licence | Accepted |
| D-004 | 2026-12-29 | Average precision is the primary metric; train 1-29, validation 30-34, test 35-49; 10 seeds for final experiments | Suits imbalanced data and a deployment-like setting | Accepted |
| D-005 | 2026-12-29 | Develop on Python 3.12 | Current scikit-learn needs 3.12 or newer; PyTorch publishes Windows builds for it | Accepted |
| D-006 | 2026-12-29 | Install only pytest and Ruff in Phase 00 | ML and GPU packages wait for dataset and architecture approval | Accepted |
| D-007 | 2026-12-29 | Keep pip cache and temporary files in `.cache/` on D: | C: had about 0.1 GB free | Accepted |
| D-008 | 2026-12-29 | Present the project as AML research | Elliptic labels illicit entities, not card fraud | Accepted |
| D-009 | 2026-12-29 | MIT licence for original source code only | Datasets keep their own terms | Accepted |
| D-010 | 2026-12-29 | Default branch is `main` | Common convention | Accepted |
| D-011 | 2026-12-29 | Pause Phase 01 before download and installation | C: had 9.23 GB free against a 10 GB minimum, and free RAM was below 0.5 GB | Resolved |
| D-012 | 2026-12-29 | Add NumPy, pandas and PyArrow | Needed for ingestion and loading | Accepted |
| D-013 | 2026-12-29 | Lower the ingestion RAM requirement from 4 GB to 1.5 GB free | The first figure was a guess; streaming from the zip peaked at about 600 MB | Accepted |
| D-014 | 2026-12-29 | The loader refuses test data unless `final_evaluation=True` | Keeps the test period reserved | Accepted |
| D-015 | 2026-12-29 | Evaluation protocol is final: 30 tuning trials per family, tuning seed 0, 2,000 bootstrap samples, no refit on validation | Fixed before any model was trained | Accepted |
| D-016 | 2026-12-29 | Leave parent block-height features f101, f102 and f104 out of the separate experiment | In training they almost perfectly separate early from late periods, so they act as a clock | Accepted |
| D-017 | 2026-12-29 | Use CPU PyTorch and a small custom GraphSAGE layer | The graph fits in memory; the GPU build needs several GB more, and one layer does not justify a graph library | Accepted |
| D-018 | 2026-12-29 | Both GNN controls reuse the GNN's settings instead of being tuned | Saves time and isolates the effect of links. Decided before the test period was scored | Accepted |
| D-019 | 2026-12-30 | Speed up the bootstrap after the first analysis run timed out | Same method and samples; matched the old code on synthetic data. No results had been seen | Accepted |
| D-020 | 2026-12-30 | Dashboard is one static HTML file built from saved results | Needs no server or extra packages, and cannot retrain models | Accepted |
| D-021 | 2026-12-30 | Replace the real 120-transaction graph sample with a synthetic one, and remove the real sample from the unpublished Git history | The licence does not allow sharing adapted data. Commit order, dates and results are unchanged, but commit IDs from Phase 02 on are new | Accepted |

## Open questions

- May Elliptic++ address links be used for a shared-address check, given that no licence is stated?
