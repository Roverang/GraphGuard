"""Read the feature manifest and list which features an experiment may use."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

SCOPES = frozenset({"local", "aggregated"})
USES = frozenset({"split_only", "primary", "separate", "excluded"})


@dataclass(frozen=True)
class FeatureGroup:
    name: str
    first: int
    last: int
    scope: str
    use: str
    unidentified: tuple[int, ...]
    rationale: str
    sources: tuple[str, ...]
    time_proxies: tuple[int, ...] = ()

    @property
    def usable(self) -> tuple[int, ...]:
        """Documented feature numbers in this group that do not reveal the time step."""
        blocked = {*self.unidentified, *self.time_proxies}
        return tuple(i for i in range(self.first, self.last + 1) if i not in blocked)


@dataclass(frozen=True)
class FeatureManifest:
    feature_count: int
    groups: tuple[FeatureGroup, ...]

    def allowed(self, use: str) -> tuple[int, ...]:
        """Return usable feature numbers for one use. Unidentified features never appear."""
        if use not in USES:
            raise ValueError(f"unknown use {use!r}; expected one of {sorted(USES)}")
        return tuple(i for group in self.groups if group.use == use for i in group.usable)


def load_manifest(path: Path) -> FeatureManifest:
    """Load a manifest, raising ValueError unless it covers every feature exactly once."""
    with path.open("rb") as file:
        raw = tomllib.load(file)

    groups = tuple(
        FeatureGroup(
            **{
                **group,
                "unidentified": tuple(group["unidentified"]),
                "sources": tuple(group["sources"]),
                "time_proxies": tuple(group.get("time_proxies", ())),
            }
        )
        for group in raw["groups"]
    )
    for group in groups:
        if group.scope not in SCOPES or group.use not in USES:
            raise ValueError(f"group {group.name!r} has an invalid scope or use")
        if not all(group.first <= i <= group.last for i in group.unidentified + group.time_proxies):
            raise ValueError(f"group {group.name!r} blocks features outside its range")
        if not group.sources or not set(group.sources) <= raw["sources"].keys():
            raise ValueError(f"group {group.name!r} has missing or undefined sources")

    covered = [i for group in groups for i in range(group.first, group.last + 1)]
    if covered != list(range(1, raw["feature_count"] + 1)):
        raise ValueError("groups must cover every feature exactly once, in order")
    return FeatureManifest(raw["feature_count"], groups)
