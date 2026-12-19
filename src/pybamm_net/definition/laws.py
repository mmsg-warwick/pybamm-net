"""Constitutive laws as declarations: what is arguable about a model.

A law here says which law it is and which species it is about. It holds no
parameter and no equation: its parameters are named, and its equations written,
when the model is built.
"""

from dataclasses import dataclass, fields
from typing import ClassVar, Literal

from .declarations import Species

#: The slots that the laws of a phase fill, in the order they are printed.
PHASE_SLOTS = ("mixing", "mechanics", "charge", "transport")
#: A phase may have several transport laws, each for its own species.
REPEATABLE_SLOTS = ("transport",)
#: The slot of a reaction.
REACTION_SLOTS = ("kinetics",)


@dataclass(frozen=True)
class Law:
    """A constitutive law. Each kind of law fills one slot of a phase or of a
    reaction, named by ``slot``."""

    slot: ClassVar[str]
    #: What the law brings in when it is a constraint on the species of a
    #: phase: the multiplier that takes the place of the composition it fixes.
    multiplier: ClassVar[str | None] = None
    #: Whether a model solves for that multiplier.
    multiplier_solved: ClassVar[bool] = True
    #: Laws that the phase must have for this one to hold, by class.
    requires: ClassVar[tuple[type["Law"], ...]] = ()

    def __post_init__(self):
        for species in self.species:
            if not isinstance(species, Species):
                msg = f"{type(self).__name__} needs Species, not {species!r}"
                raise TypeError(msg)
        if len(set(self.species)) != len(self.species):
            msg = f"{type(self).__name__} is given a species twice: {self}"
            raise ValueError(msg)

    @property
    def species(self) -> tuple[Species, ...]:
        """The species that the law is about."""
        return tuple(
            getattr(self, field.name) for field in fields(self) if field.type is Species
        )

    def __str__(self) -> str:
        arguments = []
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Law | Species):
                arguments.append(f"{field.name}={value}")
            elif value != field.default:
                arguments.append(f"{field.name}={value!r}")
        name = type(self).__name__
        return f"{name}({', '.join(arguments)})" if arguments else name


# Mixing: the free energy of mixing of a phase ------------------------------------


@dataclass(frozen=True)
class Mixing(Law):
    """A free energy of mixing. It names the species whose occupancies are the
    compositions it is a function of: the unknowns of the phase."""

    slot: ClassVar[str] = "mixing"

    @property
    def compositions(self) -> tuple[Species, ...]:
        """The species whose occupancies the law is a function of."""
        raise NotImplementedError


@dataclass(frozen=True)
class Incompressible(Law):
    """The phase does not change its volume under pressure: its species fill
    it. One composition is fixed by the others, and the pressure takes its
    place; no model solves for the pressure at present."""

    slot: ClassVar[str] = "mechanics"
    multiplier: ClassVar[str] = "pressure"
    multiplier_solved: ClassVar[bool] = False


@dataclass(frozen=True)
class Electroneutral(Law):
    """The charges of the species of the phase cancel at every point. One
    composition is fixed by the others, and the electric potential takes its
    place."""

    slot: ClassVar[str] = "charge"
    multiplier: ClassVar[str] = "potential"


@dataclass(frozen=True)
class LatticeGas(Mixing):
    """A guest on the sites of a host, with an interaction between guests (SEI
    2, Eq. 7). The composition is the fraction of the sites that are filled.

    Parameters
    ----------
    guest
        The species on the sites.
    host
        The species whose sites they are.
    """

    guest: Species
    host: Species
    requires: ClassVar[tuple[type[Law], ...]] = (Incompressible,)

    @property
    def compositions(self):
        return (self.guest,)


@dataclass(frozen=True)
class RedlichKister(Mixing):
    """A guest on the sites of a host, with a Redlich-Kister expansion of the
    excess free energy in ``terms`` terms."""

    guest: Species
    host: Species
    terms: int = 1
    requires: ClassVar[tuple[type[Law], ...]] = (Incompressible,)

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.terms, bool) or not isinstance(self.terms, int):
            msg = f"RedlichKister needs a number of terms, not {self.terms!r}"
            raise TypeError(msg)
        if self.terms < 1:
            msg = f"RedlichKister needs at least one term, not {self.terms}"
            raise ValueError(msg)

    @property
    def compositions(self):
        return (self.guest,)


@dataclass(frozen=True)
class SolvationMixture(Mixing):
    """A salt in a solvent, each ion binding a number of solvent molecules (SEI
    2, Eq. 14). It is written for a neutral, incompressible mixture, in which
    the two ions have the same occupancy and the solvent fills the rest; that
    occupancy is the composition.

    Parameters
    ----------
    solvent, cation, anion
        The three species of the mixture.
    """

    solvent: Species
    cation: Species
    anion: Species
    requires: ClassVar[tuple[type[Law], ...]] = (Incompressible, Electroneutral)

    def __post_init__(self):
        super().__post_init__()
        if self.cation.charge + self.anion.charge != 0 or self.cation.charge <= 0:
            msg = (
                f"SolvationMixture needs a cation and an anion of opposite "
                f"charges, not {self.cation} ({self.cation.charge:+d}) and "
                f"{self.anion} ({self.anion.charge:+d})"
            )
            raise ValueError(msg)
        if self.solvent.charge != 0:
            msg = f"SolvationMixture needs a neutral solvent, not {self.solvent}"
            raise ValueError(msg)

    @property
    def compositions(self):
        return (self.cation,)


# Transport -----------------------------------------------------------------------


@dataclass(frozen=True)
class Transport(Law):
    """A law for the fluxes of some of the species of a phase."""

    slot: ClassVar[str] = "transport"

    @property
    def moves(self) -> tuple[Species, ...]:
        """The species whose fluxes the law gives."""
        return self.species


@dataclass(frozen=True)
class LatticeDiffusion(Transport):
    """Diffusion of a species on a lattice, down the gradient of its chemical
    potential."""

    species_moved: Species

    def __str__(self) -> str:
        return f"LatticeDiffusion({self.species_moved})"


@dataclass(frozen=True)
class Conduction(Transport):
    """Ohm's law for a charged species, such as the electrons of an active
    material."""

    carrier: Species

    def __post_init__(self):
        super().__post_init__()
        if self.carrier.charge == 0:
            msg = f"Conduction needs a charged species, not {self.carrier}"
            raise ValueError(msg)

    def __str__(self) -> str:
        return f"Conduction({self.carrier})"


@dataclass(frozen=True)
class TwoCarrierTransport(Transport):
    """Coupled transport of two charged species, with their three Onsager
    coefficients given as a diffusivity, a conductivity and a transference
    number: an electrolyte, or a mixed conductor such as an SEI."""

    first: Species
    second: Species

    def __post_init__(self):
        super().__post_init__()
        for carrier in (self.first, self.second):
            if carrier.charge == 0:
                msg = f"TwoCarrierTransport needs charged species, not {carrier}"
                raise ValueError(msg)

    def __str__(self) -> str:
        return f"TwoCarrierTransport({self.first}, {self.second})"


# Kinetics ------------------------------------------------------------------------


@dataclass(frozen=True)
class Kinetics(Law):
    """A law for the rate of a reaction, given its driving force."""

    slot: ClassVar[str] = "kinetics"


@dataclass(frozen=True)
class ButlerVolmer(Kinetics):
    """The rate follows the Butler-Volmer law, and the reaction runs both
    ways."""


@dataclass(frozen=True)
class Equilibrium(Kinetics):
    """The reaction is fast enough to stay at equilibrium: its driving force
    is zero, and its rate is whatever the balances need."""


@dataclass(frozen=True)
class OneWay(Kinetics):
    """A law that is cut off in one direction, for a reaction that does not
    run the other way.

    Parameters
    ----------
    law
        The law the rate follows in the direction it runs.
    direction
        "forward", the direction of the ``>>`` of the reaction, or "backward".
        It refers to the equation as written.
    """

    law: Kinetics
    direction: Literal["forward", "backward"]

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.law, Kinetics) or isinstance(
            self.law, OneWay | Equilibrium
        ):
            msg = f"OneWay needs a law for the rate, not {self.law!r}"
            raise TypeError(msg)
        if self.direction not in ("forward", "backward"):
            msg = (
                f'OneWay runs "forward" or "backward" with respect to the '
                f"equation of the reaction, not {self.direction!r}"
            )
            raise ValueError(msg)

    def __str__(self) -> str:
        return f"OneWay({self.law}, {self.direction!r})"
