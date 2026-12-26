"""Composable thermodynamic battery models on PyBaMM, with a growing SEI."""

from importlib.metadata import version

from .builder import Model
from .definition import (
    ButlerVolmer,
    Conduction,
    Constitutive,
    Defaults,
    Definition,
    Electroneutral,
    Equilibrium,
    Immobile,
    IncompleteModelError,
    Incompressible,
    LatticeDiffusion,
    LatticeGas,
    MeasuredMixing,
    OneWay,
    Phase,
    PhaseLaws,
    Reaction,
    ReactionLaws,
    RedlichKister,
    Region,
    SolvationMixture,
    Species,
    TwoCarrierTransport,
    VolumeConserving,
)
from .entry_point import EntryPoints
from .prebuilt import FullCell, FullCellWithSEI, dfn_parameter_values
from .representation import Bruggeman, PorousStack, SingleParticle

__version__ = version("pybamm-net")

#: The prebuilt models, registered under the ``models`` entry-point group:
#: functions that make them.
models = EntryPoints("models")
#: Parameter sets registered under the ``parameter_sets`` entry-point group.
parameter_sets = EntryPoints("parameter_sets")

__all__ = [
    "Bruggeman",
    "ButlerVolmer",
    "Conduction",
    "Constitutive",
    "Defaults",
    "Definition",
    "Electroneutral",
    "Equilibrium",
    "FullCell",
    "FullCellWithSEI",
    "Immobile",
    "IncompleteModelError",
    "Incompressible",
    "LatticeDiffusion",
    "LatticeGas",
    "MeasuredMixing",
    "Model",
    "OneWay",
    "Phase",
    "PhaseLaws",
    "PorousStack",
    "Reaction",
    "ReactionLaws",
    "RedlichKister",
    "Region",
    "SingleParticle",
    "SolvationMixture",
    "Species",
    "TwoCarrierTransport",
    "VolumeConserving",
    "__version__",
    "dfn_parameter_values",
    "models",
    "parameter_sets",
]
