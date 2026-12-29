# GraphGuard

**Does relational information improve illicit transaction detection compared with traditional tabular machine learning under realistic, leakage-mitigated evaluation?**

This is anti-money-laundering (AML) research on Bitcoin transactions, not a payment-card fraud detector.

GraphGuard compares three approaches on the same data, splits and metrics:

1. Tabular models: logistic regression and a tree ensemble
2. The same models with graph-derived features added
3. Graph neural networks

## Status

Phase 02 (exploratory analysis) is complete. The Elliptic data is ingested, [every published count matches](reports/DATA_QUALITY.md), and the training period is described in the [EDA report](reports/EDA_REPORT.md). **No model has been trained, and there are no results yet.**

The primary dataset is the Elliptic Bitcoin dataset. In December 2026 its publisher confirmed that 108 of its 166 features use information from after the transaction. GraphGuard excludes those features from its main experiments, but some leakage remains. See [docs/DATASET_RESEARCH.md](docs/DATASET_RESEARCH.md).

## Setup

Requires Python 3.12 or newer. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/verify_environment.py
```

If the system drive is short of space, first point pip and temporary files at another drive:

```powershell
New-Item -ItemType Directory -Force .cache\pip, .cache\tmp
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"; $env:TEMP = "$PWD\.cache\tmp"; $env:TMP = $env:TEMP
```

## Checks

```powershell
ruff check .
ruff format --check .
pytest
```

## Regenerate the analysis

After [getting the data](docs/DATA_ACQUISITION.md):

```powershell
python -m pip install -e ".[dev,eda,notebook]"
python scripts/run_eda.py
jupyter execute --inplace notebooks/01_eda.ipynb
```

If memory is short, set `$env:OPENBLAS_NUM_THREADS = "2"` first.

## Documentation

- [Project specification](docs/PROJECT_SPEC.md)
- [Dataset research](docs/DATASET_RESEARCH.md)
- [Getting the data](docs/DATA_ACQUISITION.md)
- [Evaluation protocol](docs/EVALUATION_PROTOCOL.md)
- [Roadmap](docs/ROADMAP.md)
- [Decisions](docs/DECISIONS.md)

## Data

Datasets are not included and must not be committed. Elliptic is licensed CC BY-NC-ND 4.0: non-commercial use, with no sharing of adapted versions.

## Licence

GraphGuard's original source code is under the [MIT License](LICENSE). The licence does not cover any third-party dataset, which keeps its own terms.
