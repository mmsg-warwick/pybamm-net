"""Composable thermodynamic battery models on PyBaMM, with a growing SEI."""

from importlib.metadata import version

from .builder import Model
from .definition import (
    BulkLayer,
    ButlerVolmer,
    Conduction,
    Constitutive,
    Defaults,
    Definition,
    Electroneutral,
    Equilibrium,
    ForwardOnly,
    Immobile,
    IncompleteModelError,
    Incompressible,
    LatticeDiffusion,
    LatticeGas,
    MeasuredMixing,
    Phase,
    PhaseLaws,
    PorousLayer,
    Reaction,
    ReactionLaws,
    RedlichKister,
    SolvationMixture,
    Species,
    Stack,
    TwoCarrierTransport,
    VolumeConserving,
)
from .entry_point import EntryPoints
from .prebuilt import FullCell, FullCellWithSEI, dfn_parameter_values
from .representation import (
    Bruggeman,
    EffectiveMedium,
    Multiscale,
    Shells,
    SingleParticle,
    Spheres,
)

__version__ = version("pybamm-net")

#: The prebuilt models, registered under the ``models`` entry-point group:
#: functions that make them.
models = EntryPoints("models")
#: Parameter sets registered under the ``parameter_sets`` entry-point group.
parameter_sets = EntryPoints("parameter_sets")

__all__ = [
    "Bruggeman",
    "BulkLayer",
    "ButlerVolmer",
    "Conduction",
    "Constitutive",
    "Defaults",
    "Definition",
    "EffectiveMedium",
    "Electroneutral",
    "Equilibrium",
    "ForwardOnly",
    "FullCell",
    "FullCellWithSEI",
    "Immobile",
    "IncompleteModelError",
    "Incompressible",
    "LatticeDiffusion",
    "LatticeGas",
    "MeasuredMixing",
    "Model",
    "Multiscale",
    "Phase",
    "PhaseLaws",
    "PorousLayer",
    "Reaction",
    "ReactionLaws",
    "RedlichKister",
    "Shells",
    "SingleParticle",
    "SolvationMixture",
    "Species",
    "Spheres",
    "Stack",
    "TwoCarrierTransport",
    "VolumeConserving",
    "__version__",
    "dfn_parameter_values",
    "models",
    "parameter_sets",
]
