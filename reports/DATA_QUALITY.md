# Data quality report: Elliptic

Checked on 2026-12-29 against the real dataset. **Result: no inconsistencies found, and every published count matches.**

This report covers data integrity only. It contains no exploratory analysis or model results.

## Published and ingested counts

| Item | Published | Ingested | Difference |
|---|---|---|---|
| Transactions | 203,769 | 203,769 | 0 |
| Edges | 234,355 | 234,355 | 0 |
| Illicit | 4,545 | 4,545 | 0 |
| Licit | 42,019 | 42,019 | 0 |
| Unknown | 157,205 | 157,205 | 0 |
| Time steps | 49 | 49 | 0 |
| Features, including time step | 166 | 166 | 0 |
| Total size of the CSV files (bytes) | 697,459,499 | 697,459,499 | 0 |

Published figures come from the Kaggle page. The unknown count comes from the Elliptic++ README.

## Validated on real data

By the ingestion pipeline, which stops at the first problem:

- No missing, infinite or non-numeric feature values
- No duplicate transaction IDs, and the same IDs in the feature and class files
- Only the expected class codes: `1`, `2` and `unknown`
- Every edge endpoint is a known transaction
- No edges between time steps, no self-links and no duplicate edges

By `scripts/verify_ingestion.py`, which reads the CSVs with a different parser:

- Every feature value, label and edge in the Parquet files equals the CSV value
- Partition time ranges do not overlap, IDs are disjoint, and no edges cross partitions
- The loader returns only labelled rows and only the 18 approved baseline features
- Each time step is one connected component, as published
- f2-f166 have mean 0 and variance 1 over the **whole** dataset

The last point confirms on real data that the released values were normalised using the test period.

Two full ingestion runs produced byte-identical Parquet files.

## Validated only on synthetic data

The unit tests use small made-up files. They show that bad input is rejected: duplicate IDs, unknown classes, invalid endpoints, cross-step edges, missing or malformed values, and out-of-range time steps. The real data contains none of these, so those error paths have only been exercised on synthetic data. CI runs only these tests and never downloads the dataset.

## Split

| Partition | Time steps | Transactions | Labelled | Illicit | Licit |
|---|---|---|---|---|---|
| Train | 1-29 | 120,804 | 26,381 | 2,871 | 23,510 |
| Validation | 30-34 | 15,461 | 3,513 | 591 | 2,922 |
| Test | 35-49 | 67,504 | 16,670 | Not reported | Not reported |

Test classes are left out so they do not influence design choices. They can be worked out from the published totals, so this is a discipline, not a secret.

## Resources

| Measure | Value |
|---|---|
| Peak memory, resident | 543 MB |
| Peak memory, committed | 602 MB |
| Ingestion time | 11 seconds |
| Zip | 153 MB |
| Parquet files | 82 MB |

Measured on the development laptop. Checksums and versions are in `elliptic_provenance.json`.

## Not verified

- **Feature meanings.** The file has 167 columns: an ID, the time step, then 165 values. This fits the published f1-f166 order, but the individual meanings rest on Šafář et al. and were not recomputed.
- **Labels.** The link to real-world entities was never published.
- **Shared addresses between partitions.** Elliptic does not include addresses.
- **Authenticity.** File sizes match Kaggle exactly, but Kaggle's page gave no official checksum to compare with.

## Recommendation

**Go for Phase 02**, on the condition that results are described as leakage-mitigated and make no claim about unseen entities.
