# Results

**In this test, relational information did not beat the best tabular model.** On the later test period, gradient boosting on 18 transaction features reached an average precision (AP) of 0.620. Adding our graph features gave 0.528, and GraphSAGE gave 0.584.

Settings, thresholds and comparisons were committed (`b16a5b5`) before the test period was scored, once. Full numbers: [test_results.json](experiments/test_results.json).

## Test results

The test set is time steps 35-49: 16,670 labelled transactions, 1,083 illicit (6.5%). A random ranking has an expected AP of about 0.065. Values are means over 10 seeds (one run for logistic regression).

| Model | Validation AP | Test AP | 95% interval | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| **Tabular** | | | | | | | |
| Logistic regression | 0.649 | 0.553 | 0.519-0.590 | 0.781 | 0.828 | 0.623 | 0.711 |
| Random forest | 0.683 | 0.606 | 0.576-0.637 | 0.858 | 0.834 | 0.474 | 0.604 |
| Gradient boosting (chosen baseline) | 0.688 | 0.620 | 0.591-0.649 | 0.862 | 0.929 | 0.216 | 0.343 |
| **Tabular + our graph features** | | | | | | | |
| Logistic regression | 0.739 | 0.607 | 0.578-0.638 | 0.798 | 0.310 | 0.666 | 0.423 |
| Random forest | 0.716 | 0.538 | 0.506-0.570 | 0.847 | 0.726 | 0.508 | 0.597 |
| Gradient boosting | 0.801 | 0.528 | 0.497-0.558 | 0.868 | 0.564 | 0.490 | 0.525 |
| **Tabular + supplied parent statistics** | | | | | | | |
| Logistic regression | 0.714 | 0.617 | 0.587-0.647 | 0.796 | 0.770 | 0.581 | 0.662 |
| Random forest | 0.714 | 0.546 | 0.514-0.578 | 0.872 | 0.758 | 0.494 | 0.597 |
| Gradient boosting | 0.749 | 0.569 | 0.539-0.599 | 0.874 | 0.772 | 0.489 | 0.598 |
| **Graph neural network** | | | | | | | |
| GraphSAGE | 0.830 | 0.584 | 0.553-0.616 | 0.879 | 0.282 | 0.718 | 0.403 |
| Control: no links | 0.730 | 0.538 | 0.506-0.573 | 0.843 | 0.478 | 0.645 | 0.497 |
| Control: shuffled links | 0.716 | 0.554 | 0.521-0.589 | 0.861 | 0.392 | 0.675 | 0.467 |
| **Leaky reference (not usable)** | | | | | | | |
| Random forest | 0.980 | 0.773 | 0.750-0.795 | 0.905 | 0.751 | 0.725 | 0.737 |
| Gradient boosting | 0.975 | 0.773 | 0.752-0.796 | 0.913 | 0.731 | 0.722 | 0.726 |

## Planned comparisons

A gain is reliable if the whole 95% interval is above zero and it survives removing any one time step.

| Comparison | AP change | 95% interval | Reliable gain |
|---|---|---|---|
| Our graph features vs baseline | -0.092 | -0.116 to -0.068 | No |
| Supplied parent statistics vs baseline | -0.051 | -0.074 to -0.029 | No |
| GraphSAGE vs baseline | -0.036 | -0.055 to -0.016 | No |
| GraphSAGE vs same network without links | +0.046 | +0.032 to +0.060 | Yes |
| GraphSAGE vs shuffled links | +0.030 | +0.016 to +0.044 | Yes |
| Leaky reference vs baseline | +0.153 | +0.133 to +0.173 | Yes, but from future information |

Graph features changed AP by +0.054 for logistic regression and -0.068 for random forest.

## What this shows

- **Links carry some signal.** GraphSAGE beat both controls. The controls reused its settings, which may put them at a slight disadvantage.
- **The validation gain did not last.** Graph features and GraphSAGE led on validation (0.801 and 0.830 against 0.688) but lost on test. Relational patterns that shift over time are a plausible reason, but we did not test the cause.
- **Every model fails after step 42.** The baseline's AP falls from 0.773 in steps 35-42 to 0.024 in steps 43-49, close to the 0.025 expected at random. The best model in the later period reached only 0.056. This coincides with a dark-market shutdown reported in earlier work.
- **Thresholds did not transfer.** At its validation threshold, the baseline catches 21.6% of illicit transactions, all before step 43. Logistic regression has the best F1 of the non-leaky models (0.711), despite a lower AP.
- **Leakage inflates results.** Features containing future information raise test AP to 0.773.

By majority vote over seeds, 304 of 1,083 illicit transactions were missed by the baseline, its graph version and GraphSAGE alike; 159 of those are among the 169 in steps 43-49. GraphSAGE alone caught 236, but it also raised about 2,026 false alarms per run, against 21 for the baseline.

## Limitations

- Some leakage remains: the released values were normalised using all time periods, including the test period.
- Addresses may be shared between training and test. This is not evidence about unseen entities.
- Labels were assigned by entity and cannot be checked. Only labelled transactions are scored.
- Model selection used five validation steps, and the test covers one market disruption. Results may differ in other periods.
- Intervals reflect resampled test transactions, with AP averaged over seeds. They do not include uncertainty from tuning or from linked transactions being dependent.
- Each network used one architecture family and 30 tuning trials. This does not show that no graph model can win.
