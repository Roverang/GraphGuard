"""Report whether this machine can run GraphGuard. Standard library only.

Usage: python scripts/verify_environment.py
Exits with 1 if a required check fails. Warnings do not change the exit code.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 12)
MIN_PROJECT_FREE_GB = 5.0
MIN_TEMP_FREE_GB = 2.0

REQUIRED_DIRS = (
    "configs",
    "data/raw",
    "data/processed",
    "notebooks",
    "src/graphguard/preprocessing",
    "src/graphguard/features",
    "src/graphguard/models",
    "src/graphguard/evaluation",
    "dashboard",
    "tests",
    "scripts",
    "reports",
    "docs",
    ".github/workflows",
)

OK, WARN, FAIL = "OK", "WARN", "FAIL"
Check = tuple[str, str, str]


def missing_dirs(root: Path) -> list[str]:
    return [name for name in REQUIRED_DIRS if not (root / name).is_dir()]


def check_python() -> Check:
    version = ".".join(map(str, sys.version_info[:3]))
    return (OK if sys.version_info >= MIN_PYTHON else FAIL, "Python", version)


def check_virtualenv() -> Check:
    active = sys.prefix != sys.base_prefix
    return (OK if active else WARN, "Virtual environment", "active" if active else "not active")


def check_package() -> Check:
    found = importlib.util.find_spec("graphguard") is not None
    detail = "importable" if found else 'missing; run: python -m pip install -e ".[dev]"'
    return (OK if found else FAIL, "graphguard package", detail)


def check_layout() -> Check:
    missing = missing_dirs(PROJECT_ROOT)
    return (FAIL if missing else OK, "Project folders", ", ".join(missing) or "all present")


def check_disk(label: str, path: Path, minimum_gb: float) -> Check:
    free_gb = shutil.disk_usage(path).free / 1024**3
    detail = f"{free_gb:.1f} GB free (want {minimum_gb:.0f} GB)"
    return (OK if free_gb >= minimum_gb else WARN, label, detail)


def check_git() -> Check:
    found = shutil.which("git") is not None
    return (OK if found else FAIL, "Git", "found" if found else "not found")


def check_gpu() -> Check:
    """The GPU is optional, so its absence is only a warning."""
    if shutil.which("nvidia-smi") is None:
        return (WARN, "NVIDIA GPU", "not detected; CPU only")
    query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    try:
        result = subprocess.run(query, capture_output=True, text=True, timeout=20, check=True)
    except (subprocess.SubprocessError, OSError) as error:
        return (WARN, "NVIDIA GPU", f"nvidia-smi failed: {type(error).__name__}")
    return (OK, "NVIDIA GPU", result.stdout.strip().replace("\n", "; "))


def run_checks() -> list[Check]:
    return [
        check_python(),
        check_virtualenv(),
        check_package(),
        check_layout(),
        check_git(),
        check_disk("Project disk", PROJECT_ROOT, MIN_PROJECT_FREE_GB),
        check_disk("Temp disk", Path(tempfile.gettempdir()), MIN_TEMP_FREE_GB),
        check_gpu(),
    ]


def main() -> int:
    checks = run_checks()
    for status, name, detail in checks:
        print(f"[{status:<4}] {name}: {detail}")
    return int(any(status == FAIL for status, _, _ in checks))


if __name__ == "__main__":
    raise SystemExit(main())
