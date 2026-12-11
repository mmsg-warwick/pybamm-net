"""Lazy, dict-like access to the models and parameter sets of this package."""

from collections.abc import Iterator, Mapping
from importlib.metadata import EntryPoint, entry_points
from typing import Any

_PACKAGE = __name__.split(".")[0]


class EntryPoints(Mapping):
    """The entry points this package registers in ``group``, loaded on access.

    The groups ``models`` and ``parameter_sets`` are shared with other PyBaMM
    projects, so only entries that point into this package are listed.
    """

    def __init__(self, group: str):
        self.group = group

    def _entries(self) -> dict[str, EntryPoint]:
        return {
            ep.name: ep
            for ep in entry_points(group=self.group)
            if ep.value.startswith(f"{_PACKAGE}.")
        }

    def __getitem__(self, name: str) -> Any:
        return self._entries()[name].load()

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries())

    def __len__(self) -> int:
        return len(self._entries())

    def __repr__(self) -> str:
        return f"EntryPoints({self.group!r}, {sorted(self)})"
