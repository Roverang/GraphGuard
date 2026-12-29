# Evaluation protocol

**Status: final, 2026-12-29**, fixed before any model was trained. Settings are in `configs/evaluation.toml`. Later changes must be logged in `DECISIONS.md` with a reason, and none may be based on test results.

The experiment is leakage-mitigated, not leakage-free.

## Prediction setting

Score each transaction when it occurs, using only information available at that moment. In the graph, a transaction can see the transactions it spends from (parents) but not those that later spend its outputs (children).

## Splits

| Set | Time steps | Use |
|---|---|---|
| Train | 1-29 | Fit models and preprocessing |
| Validation | 30-34 | Tune, stop early and choose thresholds |
| Test | 35-49 | Final scoring only |

- The train/test boundary matches the original paper (first 34 steps, last 15 steps).
- Models are not refitted on validation data before testing, so thresholds stay valid.
- Random splits are not used for any headline result.
- Unknown-label transactions are never counted in losses or metrics. They may provide context as graph neighbours.

If IEEE-CIS is used instead, split by `TransactionDT`, leave a gap between sets for late labels, and report unseen entities separately.

## Leakage risks and controls

| Source | How it leaks | Control |
|---|---|---|
| Feature engineering | Released columns summarise activity after the transaction | Use only features allowed by `configs/elliptic_features.toml` |
| Released values | Normalised with whole-dataset statistics | Cannot be undone; disclose as a limitation |
| Feature engineering | Scalers or selection fitted on all data | Fit on training steps only |
| Graph construction | Test nodes and edges visible while training | Train on the graph of training steps only |
| Graph construction | Child edges reveal what happened to the funds | Pass messages from parent to child only |
| Graph features | Degree or centrality computed on the full graph | Compute from parents and earlier steps only |
| Neighbour labels | A neighbour's label may not be known yet | Do not use labels as features |
| Cross-split relations | The same address appears in training and test | Cannot be removed with Elliptic alone; report as a limitation |
| Batch statistics | Batch normalisation mixes periods | Freeze statistics at training values |
| Repeated testing | Choosing models by test score | Validation decides; test is scored once per frozen configuration |

Elliptic has no edges between time steps, so a temporal split creates no cross-split edges. Phase 01 must confirm this with a test.

## Class imbalance

- Keep the natural class ratio in validation and test.
- Handle imbalance through class weights, tuned on validation. Any resampling is limited to training data.
- Always report the positive rate next to AP, because it is the score of a random ranking.
- Accuracy is not reported as a headline metric.

## Metrics

| Metric | Role |
|---|---|
| Average precision (AP), illicit class | **Primary** |
| ROC-AUC | Secondary; can look strong under imbalance |
| Precision, recall, F1 for the illicit class | At the threshold that maximises validation F1; ties take the highest threshold |
| Confusion matrix | At the same threshold, as counts |
| AP and F1 by time step | Shows change over time |

### Average precision is not trapezoidal PR-AUC

AP sums precision at each threshold, weighted by the increase in recall: `AP = sum((R_n - R_(n-1)) * P_n)`. It does not interpolate. Trapezoidal PR-AUC joins the points with straight lines, which can overstate performance. We report AP, name it "AP", and never label it "PR-AUC". Use `average_precision_score` in scikit-learn, not `auc(recall, precision)`. Published PR-AUC values may not be comparable.

Results are reported for the full test period and separately for steps 35-42 and 43-49, because a dark market closed at step 43. Steps with few illicit transactions are shown with their counts and not interpreted alone.

## Fair comparison

- Same splits and metric code for every model.
- **Identical evaluation sets.** Every model scores every labelled transaction: 3,513 in validation and 16,670 in test. Each run saves `tx_id` and score, and comparison code must reject runs whose IDs differ. A model that cannot score a transaction may not skip it.
- 30 tuning trials per model family, using seed 0 and scored by validation AP. Search spaces are published.
- Test labels are never used to choose features, tune models or set thresholds.
- The tree model chosen for A is also used for B.
- Record training time and parameter counts.
- Include the no-edge control, plus a shuffled-edge control for the GNN. Both reuse the GNN's settings, so only the links differ. They are controls, not competitors: being untuned may put them at a slight disadvantage.

## Uncertainty and decision rule

- Run every stochastic model in the final experiments with 10 fixed seeds: 0-9. Smoke tests may use one seed. Each seed gets its own validation threshold. Deterministic models, such as logistic regression, run once. Report mean and standard deviation.
- Estimate a 95% interval for the paired AP difference with 2,000 bootstrap samples of test transactions, drawn within each time step. Every model is scored on the same samples. For models with several seeds, average AP over seeds within each sample.
- Seeds measure training noise and the bootstrap measures sampling noise. Neither covers new kinds of future crime.

We will say relational information helps only if:

1. the 95% interval for the AP gain over the best arm A model is above zero;
2. the gain is not driven by one time step; and
3. for GNNs, the real graph also beats the no-edge and shuffled-edge controls.

Otherwise we report that no reliable improvement was found.

## Residual leakage and limits

These cannot be fixed with the released data and must appear in every results write-up:

1. Released values were normalised with statistics that include the validation and test periods. Phase 01 confirmed this.
2. The same addresses, and labels derived from them, can appear in training and test. Elliptic does not publish addresses, so this cannot be measured here. Results do not show performance on unseen entities.
3. The released graph is cut off at each time step, so some parents are missing.
4. Labels come from Elliptic and cannot be checked independently.
5. The supplied parent statistics use neighbours outside the released graph, so they are not directly comparable with a GNN on that graph.

## Reproducibility

- Fix seeds for Python, NumPy, scikit-learn and PyTorch, and turn on deterministic operations where available. GPU results may still differ slightly.
- Save the configuration, Git commit, package versions and data checksum with every run.
- Lock dependency versions when the ML packages are added.
