from pathlib import Path

import pytest

from graphguard.features.manifest import load_manifest

MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "elliptic_features.toml"


def test_primary_features_are_the_documented_transaction_features():
    expected = (2, 3, 5, 6, 7, *range(9, 16), *range(17, 23))
    assert load_manifest(MANIFEST).allowed("primary") == expected


def test_future_and_unidentified_features_are_never_allowed():
    manifest = load_manifest(MANIFEST)
    allowed = {*manifest.allowed("primary"), *manifest.allowed("separate")}
    future = {*range(23, 95), *range(131, 167)}
    unidentified = {4, 8, 16, *range(113, 119), *range(149, 155)}
    assert allowed.isdisjoint(future | unidentified | {1, 101, 102, 104})


def test_neighbourhood_features_stay_out_of_the_baseline():
    manifest = load_manifest(MANIFEST)
    assert max(manifest.allowed("primary")) < 95
    assert min(manifest.allowed("separate")) >= 95


def test_unknown_use_is_rejected():
    with pytest.raises(ValueError, match="unknown use"):
        load_manifest(MANIFEST).allowed("everything")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("first = 23", "first = 24", "exactly once"),
        ("first = 23", "first = 22", "exactly once"),
        ("[4, 8, 16]", "[4, 8, 99]", "outside its range"),
        ('use = "separate"', 'use = "maybe"', "invalid scope or use"),
        ('sources = ["safar_2026", "safar_mapping"]', "sources = []", "sources"),
    ],
)
def test_broken_manifests_are_rejected(tmp_path, old, new, message):
    text = MANIFEST.read_text(encoding="utf-8")
    assert old in text
    broken = tmp_path / "features.toml"
    broken.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_manifest(broken)
