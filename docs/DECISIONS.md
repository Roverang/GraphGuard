# Decisions

Status is **Accepted** (within the Phase 00 brief) or **Proposed** (needs approval).

| ID | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D-001 | 2026-12-29 | Use Elliptic as the primary dataset | Real, native graph, time-ordered, clear licence, official download works | Proposed |
| D-002 | 2026-12-29 | Use only f2-f22 (tabular) and f95-f130 (graph-derived) in main experiments | The publisher says f23-f94 and f131-f166 contain future information | Proposed |
| D-003 | 2026-12-29 | Use IEEE-CIS as the fallback | DGraph-Fin's official host is offline; PaySim is simulated; Elliptic++ has no stated licence | Proposed |
| D-004 | 2026-12-29 | PR-AUC is the primary metric, with the temporal split and 10 seeds in the protocol | Suits imbalanced data and a deployment-like setting | Proposed |
| D-005 | 2026-12-29 | Develop on Python 3.12 | Current scikit-learn needs 3.12 or newer; PyTorch publishes Windows builds for it | Accepted |
| D-006 | 2026-12-29 | Install only pytest and Ruff in Phase 00 | ML and GPU packages wait for dataset and architecture approval | Accepted |
| D-007 | 2026-12-29 | Keep pip cache and temporary files in `.cache/` on D: | C: had about 0.1 GB free | Accepted |

## Open questions

- Which licence should the project's own code use? None has been added.
- Should the default branch be renamed from `master` to `main`?
- May Elliptic++ address links be used for a shared-address check, given that no licence is stated?
