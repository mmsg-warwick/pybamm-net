"""The definition of a model: regions, species, phases, reactions and their
constitutive laws, as data.

Nothing here knows about scales, representations of the geometry or PyBaMM, so
that a definition does not depend on how, or with what, it is solved.
"""

from .constitutive import (
    Constitutive,
    Defaults,
    IncompleteModelError,
    PhaseLaws,
    ReactionLaws,
    ResolvedPhase,
    ResolvedReaction,
    Unknowns,
)
from .declarations import Constituent, Equation, Phase, Region, Side, Species
from .definition import Definition
from .laws import (
    ButlerVolmer,
    Charge,
    Conduction,
    Constraint,
    Electroneutral,
    Equilibrium,
    Immobile,
    Incompressible,
    Kinetics,
    LatticeDiffusion,
    LatticeGas,
    Law,
    Mechanics,
    Mixing,
    OneWay,
    OpenCircuitPotential,
    RedlichKister,
    SolvationMixture,
    Transport,
    TwoCarrierTransport,
    Volume,
    VolumeConserving,
)
from .reactions import Reaction

__all__ = [
    "ButlerVolmer",
    "Charge",
    "Conduction",
    "Constituent",
    "Constitutive",
    "Constraint",
    "Defaults",
    "Definition",
    "Electroneutral",
    "Equation",
    "Equilibrium",
    "Immobile",
    "IncompleteModelError",
    "Incompressible",
    "Kinetics",
    "LatticeDiffusion",
    "LatticeGas",
    "Law",
    "Mechanics",
    "Mixing",
    "OneWay",
    "OpenCircuitPotential",
    "Phase",
    "PhaseLaws",
    "Reaction",
    "ReactionLaws",
    "RedlichKister",
    "Region",
    "ResolvedPhase",
    "ResolvedReaction",
    "Side",
    "SolvationMixture",
    "Species",
    "Transport",
    "TwoCarrierTransport",
    "Unknowns",
    "Volume",
    "VolumeConserving",
]
