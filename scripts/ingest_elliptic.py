"""Ingest the Elliptic zip and write a provenance record.

Usage: python scripts/ingest_elliptic.py ZIP --acquired YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import sys
import time
import zipfile
from datetime import date
from importlib.metadata import version
from pathlib import Path

from graphguard.preprocessing.ingest import OUTPUTS, ingest, sha256_of

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    "url": "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set",
    "version": 1,
    "licence": "CC BY-NC-ND 4.0",
}


def peak_memory_mb() -> dict[str, float]:
    """Peak memory of this process since it started."""
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"peak_resident": round(peak / (1024**2 if sys.platform == "darwin" else 1024), 1)}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    counters = Counters(cb=ctypes.sizeof(Counters))
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "peak_resident": round(counters.PeakWorkingSetSize / 1024**2, 1),
        "peak_committed": round(counters.PeakPagefileUsage / 1024**2, 1),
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
