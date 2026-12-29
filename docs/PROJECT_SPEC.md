# Project specification

## Question

Does relational information improve illicit transaction detection compared with traditional tabular machine learning under realistic, leakage-mitigated evaluation?

GraphGuard is anti-money-laundering (AML) research on Bitcoin transactions. It is not a study of payment-card fraud.

A clear "no" or "only under certain conditions" is a successful outcome.

## Planned comparison

Final algorithm choices depend on the dataset passing the Phase 01 checks. The feature groups below assume Elliptic.

| Arm | Models | Inputs | What it tests |
|---|---|---|---|
| A. Tabular | Logistic regression; random forest or gradient-boosted trees | 18 documented transaction features | Baseline without relations |
| B. Graph-enhanced | Same models as A | A + our own features from the released graph, using earlier transactions only | Value of relations as features |
| B2. Supplied aggregates | Same models as A | A + the 30 documented parent statistics | Value of the supplied graph features; reported separately because they use neighbours outside the released graph |
| C. GNN | GraphSAGE first; at most one more | Same features as A + parent-to-child edges | Value of learned relations |
| C0. No-edge control | Same network as C with edges removed | Same features as A | Separates graph value from network value |
| L. Leaky reference | Same models as A | All features | Size of the inflation; never a headline result |

The main contrasts are B against A, and C against both A and C0.

GraphSAGE comes first because it is designed to apply to unseen nodes, which matches a temporal test.

## In scope

- Reproducible data preparation, features, models and evaluation
- Uncertainty estimates and per-period results
- A results dashboard in a later phase

## Out of scope

- Real-time serving, streaming, cloud deployment or a graph database
- New GNN architectures
- Claims about card fraud based on Bitcoin data

## Success criteria

- One documented command reproduces each reported result.
- Every model uses the same splits, metrics and tuning budget.
- Leakage controls are covered by automated tests.
- Conclusions include uncertainty and limitations.

## Constraints

- 16 GB RAM, 4 GB GPU memory and limited disk space
- Non-commercial data licence with no redistribution of adapted data
