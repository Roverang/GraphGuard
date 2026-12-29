# Roadmap

All phases were completed by 2026-12-30. See the [results](../reports/RESULTS.md).

| Phase | Goal | Done when |
|---|---|---|
| 00 Foundation | Audit, dataset research, scaffold, protocol | Checks pass and the dataset is approved |
| 01 Data and leakage checks | Download, validate and split the data | Data tests pass; go/no-go on the dataset |
| 02 Exploratory analysis | Describe labels, time shift and graph structure using training data | Findings written up; protocol frozen |
| 03 Tabular baselines | Arm A and the leaky reference | Validation results reproducible |
| 04 Graph-enhanced models | Arm B | Graph features pass leakage tests |
| 05 GNNs | Arm C and its controls | Runs fit in 4 GB of GPU memory or on CPU |
| 06 Final evaluation | Score the test period once and analyse | Report complete, including limitations |
| 07 Dashboard | Present the results | Dashboard shows only saved results |
| 08 Release | README, interview preparation, final checks | Full test suite passes |

## Phase 02 scope

Completed on 2026-12-29. See the [EDA report](../reports/EDA_REPORT.md).

## Phase 01 scope

Completed on 2026-12-29. See the [data quality report](../reports/DATA_QUALITY.md).

1. Free space on C: and set up Kaggle access (user action).
2. Download the approved dataset to `data/raw/` and record file sizes and SHA-256 checksums.
3. Add only the packages needed for loading and validation, such as pandas and pyarrow.
4. Read Šafář et al. (2026) in full and confirm how the f1-f166 numbering maps to the CSV columns.
5. Write a loader that converts the raw files to typed Parquet.
6. Test node, edge and label counts, unique IDs, missing values, and that no edge crosses time steps.
7. Create the temporal split and the allowed-feature list, with tests that block excluded columns.
8. Write a short data-quality report with a go/no-go recommendation.

Phase 01 excludes exploratory analysis beyond validation, feature engineering, model training and dashboard work.
