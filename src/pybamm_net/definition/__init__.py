"""The definition of a model: regions, species, phases, reactions and their
constitutive laws, as data.

Nothing here knows about scales, representations of the geometry or PyBaMM, so
that a definition does not depend on how, or with what, it is solved.
"""

from .constitutive import Constitutive, PhaseLaws, Unknowns
from .declarations import Constituent, Equation, Phase, Region, Side, Species
from .laws import (
    ButlerVolmer,
    Conduction,
    Electroneutral,
    Equilibrium,
    Incompressible,
    Kinetics,
    LatticeDiffusion,
    LatticeGas,
    Law,
    Mixing,
    OneWay,
    RedlichKister,
    SolvationMixture,
    Transport,
    TwoCarrierTransport,
)
from .model import Model
from .reactions import Reaction

__all__ = [
    "ButlerVolmer",
    "Conduction",
    "Constituent",
    "Constitutive",
    "Electroneutral",
    "Equation",
    "Equilibrium",
    "Incompressible",
    "Kinetics",
    "LatticeDiffusion",
    "LatticeGas",
    "Law",
    "Mixing",
    "Model",
    "OneWay",
    "Phase",
    "PhaseLaws",
    "Reaction",
    "RedlichKister",
    "Region",
    "Side",
    "SolvationMixture",
    "Species",
    "Transport",
    "TwoCarrierTransport",
    "Unknowns",
]
