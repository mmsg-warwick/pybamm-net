"""Composable thermodynamic battery models on PyBaMM, with a growing SEI."""

from importlib.metadata import version

from .definition import Phase, Reaction, Region, Species
from .entry_point import EntryPoints

__version__ = version("pybamm-net")

#: Models registered under the ``models`` entry-point group.
models = EntryPoints("models")
#: Parameter sets registered under the ``parameter_sets`` entry-point group.
parameter_sets = EntryPoints("parameter_sets")

__all__ = [
    "Phase",
    "Reaction",
    "Region",
    "Species",
    "__version__",
    "models",
    "parameter_sets",
]
