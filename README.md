# GraphGuard

**Does relational information improve illicit transaction detection compared with traditional tabular machine learning under realistic, leakage-mitigated evaluation?**

This is anti-money-laundering (AML) research on Bitcoin transactions, not a payment-card fraud detector.

GraphGuard compares three approaches on the same data, splits and metrics:

1. Tabular models: logistic regression and a tree ensemble
2. The same models with graph-derived features added
3. Graph neural networks

**[Open the live dashboard](https://roverang.github.io/GraphGuard/)**

## Result

**No, not in this test.** The best tabular model beat both graph approaches on later, unseen time periods.

| Model | Validation AP | Test AP | 95% interval |
|---|---|---|---|
| Gradient boosting, 18 transaction features | 0.688 | **0.620** | 0.591-0.649 |
| GraphSAGE | 0.830 | 0.584 | 0.553-0.616 |
| Gradient boosting + graph features | 0.801 | 0.528 | 0.497-0.558 |
| Leaky reference (uses future information) | 0.975 | 0.773 | 0.752-0.796 |

AP is average precision; a random ranking would score about 0.065.

- Graph models led on validation, but the gain did not carry over to later data.
- Links did carry signal: GraphSAGE beat the same network with no links and with shuffled links.
- Every model fell to near-random after time step 42, when the market changed.

See the [full results and limitations](reports/RESULTS.md).

![Dashboard showing model comparisons, performance over time and a synthetic example graph](docs/images/dashboard.png)

## How it works

```mermaid
flowchart LR
    A[Elliptic data] --> B[Validate and split by time]
    B --> C[18 transaction features]
    B --> D[Links from earlier transactions]
    C --> E[Tabular models]
    C --> F[Tabular + graph features]
    D --> F
    C --> G[GraphSAGE and controls]
    D --> G
    E & F & G --> H[Freeze on validation]
    H --> I[Score test period once]
    I --> J[Report and dashboard]
```

## Data and leakage

The primary dataset is the Elliptic Bitcoin dataset. In December 2026 its publisher confirmed that 108 of its 166 features use information from after the transaction. GraphGuard excludes those features from its main experiments, but some leakage remains. See [docs/DATASET_RESEARCH.md](docs/DATASET_RESEARCH.md).

## Setup

Requires Python 3.12 or newer. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,eda]"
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

## View the dashboard

Use the [live version](https://roverang.github.io/GraphGuard/), open `dashboard/index.html` in a browser, or serve it locally at http://127.0.0.1:8765:

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory dashboard
```

## Reproduce the results

First [get the data](docs/DATA_ACQUISITION.md). Then:

```powershell
python -m pip install -e ".[dev,eda,notebook]"
python scripts/run_eda.py
python scripts/run_experiments.py tune
python scripts/run_experiments.py freeze
python scripts/run_experiments.py test
python scripts/analyse_results.py
python dashboard/build.py
```

Tuning and freezing took about 100 minutes on a laptop CPU and skip finished models. To retrain from scratch, first move `reports/experiments/`, `models/` and `data/processed/test_scores.parquet` elsewhere. The test stage refuses to run twice. If memory is short, set `$env:OPENBLAS_NUM_THREADS = "2"`.

## Documentation

- [Results](reports/RESULTS.md)
- [Interview preparation](docs/INTERVIEW_PREP.md)
- [Project specification](docs/PROJECT_SPEC.md)
- [Dataset research](docs/DATASET_RESEARCH.md)
- [Getting the data](docs/DATA_ACQUISITION.md)
- [Evaluation protocol](docs/EVALUATION_PROTOCOL.md)
- [Roadmap](docs/ROADMAP.md)
- [Decisions](docs/DECISIONS.md)

## Data

Datasets are not included and must not be committed. Elliptic is licensed CC BY-NC-ND 4.0: non-commercial use, with no sharing of adapted versions.

## AI assistance

GraphGuard was built with substantial help from Claude Code, an AI coding assistant. It wrote much of the code, analysis and documentation under the author's direction. All reported results come from running the code in this repository.

## Licence

GraphGuard's original source code is under the [MIT License](LICENSE). The licence does not cover any third-party dataset, which keeps its own terms.
