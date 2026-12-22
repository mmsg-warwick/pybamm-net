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
    OneWay,
    OpenCircuitPotential,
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
from .representation import Bruggeman, PorousStack, SingleParticle

__version__ = version("pybamm-net")

#: Models registered under the ``models`` entry-point group.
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
    "Immobile",
    "IncompleteModelError",
    "Incompressible",
    "LatticeDiffusion",
    "LatticeGas",
    "Model",
    "OneWay",
    "OpenCircuitPotential",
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
    "models",
    "parameter_sets",
]
