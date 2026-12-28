"""The definition of a model: species, phases, the layers they are in,
reactions and their constitutive laws, as data.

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
from .declarations import Constituent, Equation, Phase, Side, Species
from .definition import Definition
from .laws import (
    ButlerVolmer,
    Charge,
    Conduction,
    Constraint,
    Electroneutral,
    Equilibrium,
    ForwardOnly,
    Immobile,
    Incompressible,
    Kinetics,
    LatticeDiffusion,
    LatticeGas,
    Law,
    MeasuredMixing,
    Mechanics,
    Mixing,
    RedlichKister,
    SolvationMixture,
    Transport,
    TwoCarrierTransport,
    Volume,
    VolumeConserving,
)
from .layers import BulkLayer, Interface, PorousLayer, Stack
from .reactions import Reaction

__all__ = [
    "BulkLayer",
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
    "ForwardOnly",
    "Immobile",
    "IncompleteModelError",
    "Incompressible",
    "Interface",
    "Kinetics",
    "LatticeDiffusion",
    "LatticeGas",
    "Law",
    "MeasuredMixing",
    "Mechanics",
    "Mixing",
    "Phase",
    "PhaseLaws",
    "PorousLayer",
    "Reaction",
    "ReactionLaws",
    "RedlichKister",
    "ResolvedPhase",
    "ResolvedReaction",
    "Side",
    "SolvationMixture",
    "Species",
    "Stack",
    "Transport",
    "TwoCarrierTransport",
    "Unknowns",
    "Volume",
    "VolumeConserving",
]
