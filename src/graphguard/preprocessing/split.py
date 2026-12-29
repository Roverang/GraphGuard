"""The approved temporal split: train 1-29, validation 30-34, test 35-49."""

from __future__ import annotations

from enum import StrEnum


class Partition(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


TIME_STEPS = {
    Partition.TRAIN: range(1, 30),
    Partition.VALIDATION: range(30, 35),
    Partition.TEST: range(35, 50),
}


def partition_of(time_step: int) -> Partition:
    """Return the partition for a time step, raising ValueError outside 1-49."""
    for partition, steps in TIME_STEPS.items():
        if time_step in steps:
            return partition
    raise ValueError(f"time step {time_step!r} is outside 1-49")
