import pytest

from graphguard.preprocessing.labels import Label, is_supervised, parse_label
from graphguard.preprocessing.split import TIME_STEPS, Partition, partition_of


def test_partitions_cover_each_step_once_in_time_order():
    steps = [step for partition in Partition for step in TIME_STEPS[partition]]
    assert steps == list(range(1, 50))


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (1, Partition.TRAIN),
        (29, Partition.TRAIN),
        (30, Partition.VALIDATION),
        (34, Partition.VALIDATION),
        (35, Partition.TEST),
        (49, Partition.TEST),
    ],
)
def test_partition_boundaries(step, expected):
    assert partition_of(step) is expected


@pytest.mark.parametrize("step", [0, 50, -1, 29.5])
def test_invalid_time_steps_are_rejected(step):
    with pytest.raises(ValueError, match="outside 1-49"):
        partition_of(step)


def test_label_mapping_and_supervision():
    assert parse_label("1") is Label.ILLICIT
    assert parse_label("2") is Label.LICIT
    assert parse_label("unknown") is Label.UNKNOWN
    assert [is_supervised(label) for label in Label] == [True, True, False]


@pytest.mark.parametrize("code", ["", "3", "0", " 1", "Unknown"])
def test_unexpected_labels_are_not_repaired(code):
    with pytest.raises(ValueError, match="unexpected class code"):
        parse_label(code)
