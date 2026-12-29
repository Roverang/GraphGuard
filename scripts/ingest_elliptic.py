"""Ingest the Elliptic zip and write a provenance record.

Usage: python scripts/ingest_elliptic.py ZIP --acquired YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import zipfile
from datetime import date
from importlib.metadata import version
from pathlib import Path

from graphguard.preprocessing.ingest import OUTPUTS, ingest, sha256_of
from graphguard.resources import peak_memory_mb

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    "url": "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set",
    "version": 1,
    "licence": "CC BY-NC-ND 4.0",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--acquired", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument(
        "--provenance", type=Path, default=ROOT / "reports" / "elliptic_provenance.json"
    )
    args = parser.parse_args()

    started = time.perf_counter()
    summary = ingest(args.zip, args.output)
    seconds = round(time.perf_counter() - started, 1)
    memory = peak_memory_mb()

    with zipfile.ZipFile(args.zip) as archive:
        members = {item.filename: item.file_size for item in archive.infolist()}
    record = {
        "source": SOURCE,
        "acquired": args.acquired.isoformat(),
        "archive": {"bytes": args.zip.stat().st_size, "sha256": sha256_of(args.zip)},
        "archive_members_bytes": members,
        "outputs": {
            name: {
                "bytes": (args.output / name).stat().st_size,
                "sha256": sha256_of(args.output / name),
            }
            for name in OUTPUTS
        },
        "summary": summary,
        "run": {
            "seconds": seconds,
            "memory_mb": memory,
            "python": platform.python_version(),
            "pandas": version("pandas"),
            "pyarrow": version("pyarrow"),
        },
    }
    args.provenance.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
