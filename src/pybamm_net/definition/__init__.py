"""The definition of a model: regions, species, phases and reactions as data.

Nothing here knows about scales, representations of the geometry or PyBaMM, so
that a definition does not depend on how, or with what, it is solved.
"""

from .declarations import Constituent, Equation, Phase, Region, Side, Species
from .reactions import Reaction

__all__ = [
    "Constituent",
    "Equation",
    "Phase",
    "Reaction",
    "Region",
    "Side",
    "Species",
]
