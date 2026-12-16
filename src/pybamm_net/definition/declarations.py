"""Regions, species and phases, and the sides of an equation between them."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Region:
    """A place that exists in the model, such as the particles of an electrode
    or its pores. It has no shape, size or scale: those belong to the
    representation of the geometry, chosen when the model is built."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Species:
    """A species, with its charge number."""

    name: str
    charge: int = 0

    def __post_init__(self):
        if isinstance(self.charge, bool) or not isinstance(self.charge, int):
            msg = (
                f"The charge of species {self.name!r} must be an integer, "
                f"not {self.charge!r}"
            )
            raise TypeError(msg)

    def __str__(self) -> str:
        return self.name


def _coefficient(value):
    """A stoichiometric coefficient: a positive integer or fraction, kept exact
    so that conservation of charge can be checked exactly."""
    if isinstance(value, bool) or not isinstance(value, int | Fraction):
        msg = (
            f"A stoichiometric coefficient must be an integer or a "
            f"fractions.Fraction, not {value!r}"
        )
        raise TypeError(msg)
    if value <= 0:
        msg = (
            f"A stoichiometric coefficient must be positive, not {value}: "
            "write the species on the other side of the equation"
        )
        raise ValueError(msg)
    return int(value) if value == int(value) else value


class _Summable:
    """The arithmetic of the sides of an equation: ``2 * a + b >> c``."""

    def _side(self) -> "Side":
        raise NotImplementedError

    def __add__(self, other):
        if not isinstance(other, _Summable):
            return NotImplemented
        return Side(self._side().terms + other._side().terms)

    def __mul__(self, coefficient):
        if isinstance(coefficient, _Summable):
            return NotImplemented
        coefficient = _coefficient(coefficient)
        return Side(tuple((c, coefficient * nu) for c, nu in self._side().terms))

    __rmul__ = __mul__

    def __rshift__(self, other):
        if not isinstance(other, _Summable):
            return NotImplemented
        return Equation(self._side(), other._side())


@dataclass(frozen=True)
class Phase:
    """The species that share a region: a mixture, whose free energy and
    transport are given later, as constitutive laws.

    Every species is declared, including those that do not move, such as the
    lattice of an active material. Each one has a balance. Nothing else is
    assumed here: electroneutrality, for one, is a law of the phase.

    ``phase[species]``, or ``phase["name of the species"]``, is that species in
    this phase, which is what the equation of a reaction is written with.

    Parameters
    ----------
    name
        Name of the phase.
    region
        The region the phase fills.
    species
        The species of the phase.
    """

    name: str
    region: Region
    species: tuple[Species, ...]

    def __post_init__(self):
        if not isinstance(self.region, Region):
            msg = f"Phase {self.name!r} needs a Region, not {self.region!r}"
            raise TypeError(msg)
        object.__setattr__(self, "species", tuple(self.species))
        if not self.species:
            msg = f"Phase {self.name!r} has no species"
            raise ValueError(msg)
        for species in self.species:
            if not isinstance(species, Species):
                msg = f"Phase {self.name!r} needs Species, not {species!r}"
                raise TypeError(msg)
        names = [species.name for species in self.species]
        if len(set(names)) != len(names):
            msg = f"Phase {self.name!r} declares a species twice: {names}"
            raise ValueError(msg)

    def __getitem__(self, species: Species | str) -> "Constituent":
        if isinstance(species, str):
            named = [s for s in self.species if s.name == species]
            if not named:
                msg = f"{species!r} is not a species of phase {self.name!r}"
                raise KeyError(msg)
            species = named[0]
        if species not in self.species:
            msg = f"{species.name!r} is not a species of phase {self.name!r}"
            raise KeyError(msg)
        return Constituent(species, self)

    def __contains__(self, species) -> bool:
        return species in self.species

    @property
    def constituents(self) -> tuple["Constituent", ...]:
        """Each species of the phase, as a species in this phase."""
        return tuple(Constituent(species, self) for species in self.species)

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Constituent(_Summable):
    """A species in a phase, such as the lithium ions of the electrolyte. It is
    what has a balance, and what a reaction makes or uses. Get it as
    ``phase[species]``."""

    species: Species
    phase: Phase

    def __post_init__(self):
        if self.species not in self.phase.species:
            msg = f"{self.species.name!r} is not a species of phase {self.phase.name!r}"
            raise ValueError(msg)

    @property
    def charge(self) -> int:
        """Charge number of the species."""
        return self.species.charge

    def _side(self) -> "Side":
        return Side(((self, 1),))

    def __str__(self) -> str:
        return f"{self.species.name}|{self.phase.name}"


@dataclass(frozen=True)
class Side(_Summable):
    """One side of an equation: species in phases with positive coefficients.
    A species written twice is counted once, with the sum of its
    coefficients."""

    terms: tuple[tuple[Constituent, int | Fraction], ...]

    def __post_init__(self):
        total: dict[Constituent, int | Fraction] = {}
        for constituent, nu in self.terms:
            total[constituent] = total.get(constituent, 0) + _coefficient(nu)
        object.__setattr__(
            self, "terms", tuple((c, _coefficient(nu)) for c, nu in total.items())
        )

    def _side(self) -> "Side":
        return self

    def __str__(self) -> str:
        return " + ".join(str(c) if nu == 1 else f"{nu} {c}" for c, nu in self.terms)


@dataclass(frozen=True)
class Equation:
    """``left >> right``: what is used on the left and made on the right when a
    reaction runs in its positive direction."""

    left: Side
    right: Side

    def __str__(self) -> str:
        return f"{self.left} >> {self.right}"
