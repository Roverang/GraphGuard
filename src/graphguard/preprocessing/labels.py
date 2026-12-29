"""Elliptic class codes and their meanings."""

from __future__ import annotations

from enum import StrEnum


class Label(StrEnum):
    ILLICIT = "illicit"
    LICIT = "licit"
    UNKNOWN = "unknown"


_CODES = {"1": Label.ILLICIT, "2": Label.LICIT, "unknown": Label.UNKNOWN}


def parse_label(code: str) -> Label:
    """Map a raw class code to a label. Unexpected codes raise instead of being repaired."""
    try:
        return _CODES[code]
    except KeyError:
        raise ValueError(
            f"unexpected class code {code!r}; expected one of {list(_CODES)}"
        ) from None


def is_supervised(label: Label) -> bool:
    """Unknown transactions stay in the graph but never count in training loss or metrics."""
    return label is not Label.UNKNOWN
