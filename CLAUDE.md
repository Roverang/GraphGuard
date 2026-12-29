# GraphGuard: working rules

Research question: does relational information improve illicit transaction detection (AML) over tabular ML under leakage-mitigated evaluation?

## Rules
- All roadmap phases are complete. The test period has been scored: do not tune or select models using its results.
- Never invent data, metrics or findings. Every reported number must come from a run in this repository or carry a citation.
- `docs/EVALUATION_PROTOCOL.md` is binding. Log any change to it in `docs/DECISIONS.md` before looking at test results.
- Choose Elliptic features only through `configs/elliptic_features.toml`. Excluded features are allowed only in the arm labelled "leaky reference".
- Call the experiment leakage-mitigated, never leakage-free. Report average precision as "AP", not "PR-AUC".
- Fit scalers, imputers, thresholds and feature selection on training or validation data only, never on test data.
- Never commit datasets, derived data, secrets, virtual environments or model weights.
- Do not push to GitHub without explicit approval.
- Do not add Claude co-author trailers to commits. The README discloses AI assistance.
- Add a dependency only in the phase that needs it.

## Commands
Use the project virtual environment (`.venv`, Python 3.12).

    python -m pip install -e ".[dev]"
    python scripts/verify_environment.py
    ruff check .
    ruff format --check .
    pytest
    python dashboard/build.py

## Development machine
- Windows 11, 16 GB RAM, RTX 3050 Laptop GPU with 4 GB of memory.
- C: and RAM are often nearly full. Before downloads or installs, require 10 GB free on C: and enough free RAM. Set `PIP_CACHE_DIR`, `TEMP` and `TMP` to folders under `.cache/` before installing packages.
