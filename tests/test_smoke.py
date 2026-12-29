"""Smoke tests: the package installs, imports and has the expected layout."""

import importlib
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

import graphguard

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_installed_metadata():
    assert graphguard.__version__ == version("graphguard")


@pytest.mark.parametrize("name", ["preprocessing", "features", "models", "evaluation"])
def test_subpackages_import(name):
    assert importlib.import_module(f"graphguard.{name}").__doc__


def test_environment_script_passes():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_environment.py")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[FAIL]" not in result.stdout


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/example.csv",
        "data/processed/example.parquet",
        ".env",
        "kaggle.json",
        "model.pt",
        ".venv/x",
    ],
)
def test_private_and_large_files_are_git_ignored(path):
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, timeout=30)
    assert result.returncode == 0, f"{path} is not ignored by Git"


def test_source_files_are_not_git_ignored():
    sources = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / "graphguard").rglob("*.py")]
    assert sources
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *sources],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.stdout == "", f"ignored source files: {result.stdout}"
