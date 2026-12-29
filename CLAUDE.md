# GraphGuard: working rules

Research question: does relational information improve fraud detection over tabular ML under leakage-safe evaluation?

## Rules
- Work on one approved phase at a time (`docs/ROADMAP.md`). Stop at the end of each phase.
- Never invent data, metrics or findings. Every reported number must come from a run in this repository or carry a citation.
- `docs/EVALUATION_PROTOCOL.md` is binding. Log any change to it in `docs/DECISIONS.md` before looking at test results.
- Do not use Elliptic features f23-f94 or f131-f166 outside the experiment arm labelled "leaky reference".
- Fit scalers, imputers, thresholds and feature selection on training or validation data only, never on test data.
- Never commit datasets, derived data, secrets, virtual environments or model weights.
- Do not push to GitHub without explicit approval.
- Add a dependency only in the phase that needs it.

## Commands
Use the project virtual environment (`.venv`, Python 3.12).

    python -m pip install -e ".[dev]"
    python scripts/verify_environment.py
    ruff check .
    ruff format --check .
    pytest

## Development machine
- Windows 11, 16 GB RAM, RTX 3050 Laptop GPU with 4 GB of memory.
- The C: drive is nearly full. Set `PIP_CACHE_DIR`, `TEMP` and `TMP` to folders under `.cache/` before installing packages.
