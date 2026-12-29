"""Constitutive laws as declarations: what is arguable about a model.

A law here says which law it is and which species it is about. It holds no
parameter and no equation: its parameters are named, and its equations written,
when the model is built.

The laws of a phase fill four slots, and those of a reaction two. Each slot
has a base class here, which says what the slot is for.
"""

from dataclasses import dataclass, fields
from typing import ClassVar

from .declarations import Species


@dataclass(frozen=True)
class Law:
    """A constitutive law. Each kind of law fills one slot of a phase or of a
    reaction, named by ``slot``."""

    slot: ClassVar[str]
    #: Laws that the phase must have for this one to hold, by class.
    requires: ClassVar[tuple[type["Law"], ...]] = ()

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            optional = field.type == (Species | None) and value is None
            if field.type in (Species, Species | None) and not (
                optional or isinstance(value, Species)
            ):
                msg = f"{type(self).__name__} needs Species, not {value!r}"
                raise TypeError(msg)
        if len(set(self.species)) != len(self.species):
            msg = f"{type(self).__name__} is given a species twice: {self}"
            raise ValueError(msg)

    @property
    def species(self) -> tuple[Species, ...]:
        """The species that the law is about."""
        return tuple(
            value
            for field in fields(self)
            if isinstance(value := getattr(self, field.name), Species)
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


@dataclass(frozen=True)
class Constraint(Law):
    """A law that fixes one composition of a phase in terms of the others, and
    brings in a multiplier in its place."""

    #: The multiplier.
    multiplier: ClassVar[str]
    #: Whether a model solves for it.
    multiplier_solved: ClassVar[bool] = True
    #: What the species it fixes does, for the description of a model.
    fixes: ClassVar[str]


# Mechanics and charge ------------------------------------------------------------


@dataclass(frozen=True)
class Mechanics(Constraint):
    """Slot ``mechanics``: how the phase answers to pressure. With the free
    energy of mixing it makes up the free energy of the phase."""

    slot: ClassVar[str] = "mechanics"


@dataclass(frozen=True)
class Charge(Constraint):
    """Slot ``charge``: how the charges of the species of the phase are
    arranged."""

    slot: ClassVar[str] = "charge"


@dataclass(frozen=True)
class Incompressible(Mechanics):
    """The phase does not change its volume under pressure: its species fill
    it. One composition is fixed by the others, that of the species which the
    free energy of mixing says fills the rest, and the pressure takes its
    place. No model solves for the pressure at present."""

    multiplier: ClassVar[str] = "pressure"
    multiplier_solved: ClassVar[bool] = False
    fixes: ClassVar[str] = "fills the rest"


@dataclass(frozen=True)
class Electroneutral(Charge):
    """The charges of the species of the phase cancel at every point. One
    composition is fixed by the others, and the electric potential takes its
    place."""

    multiplier: ClassVar[str] = "potential"
    fixes: ClassVar[str] = "balances the charge"


# Mixing --------------------------------------------------------------------------


@dataclass(frozen=True)
class Mixing(Law):
    """Slot ``mixing``: the free energy of mixing of the phase, the part of its
    free energy that depends on its composition. The chemical potentials of
    its species follow from it, and with them the open-circuit potentials of
    its reactions and the thermodynamic factor of its diffusion.

    It names the species whose occupancies it is a function of, which are the
    compositions left to solve for, and the species that fills the rest of an
    incompressible phase.

    It also says which species carry the volume of the phase: the volume of
    the phase is the sum of what those take up, each with its molar volume,
    and the others take up none. A lattice carries the volume and what sits
    on its sites does not, so a layer grows when its lattice is made and not
    when its sites are filled; in a mixture every species carries volume."""

    slot: ClassVar[str] = "mixing"

    @property
    def compositions(self) -> tuple[Species, ...]:
        """The species whose occupancies the law is a function of."""
        raise NotImplementedError

    @property
    def filler(self) -> Species:
        """The species that fills what the others leave, and so the one whose
        composition incompressibility fixes."""
        raise NotImplementedError

    @property
    def carries_volume(self) -> tuple[Species, ...]:
        """The species whose amounts make up the volume of the phase."""
        raise NotImplementedError


@dataclass(frozen=True)
class LatticeGas(Mixing):
    """A guest on the sites of a host, with an interaction between guests (SEI
    2, Eq. 7). The composition is the fraction of the sites that are filled.

    It is for a phase that stays one phase. Beyond the critical value of its
    interaction parameter, -2, the free energy has a miscibility gap, in which
    diffusion runs backwards and nothing sets the width of the interface
    between the two phases: the equations are ill-posed. The value is known
    only with the parameters, so the build cannot refuse it. A material that
    separates takes :class:`CahnHilliard`.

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

    @property
    def filler(self):
        return self.host

    @property
    def carries_volume(self):
        return (self.host,)


@dataclass(frozen=True)
class CahnHilliard(Mixing):
    """A guest on the sites of a host that separates into two phases, one
    poor and one rich in the guest: a lattice gas whose free energy also pays
    for gradients of the composition (Cahn and Hilliard),

        G = c_max R T int [g(y) + l^2 / 2 |grad y|^2] dV,

    with g the free energy of mixing of :class:`LatticeGas` and l the gradient
    length. The chemical potential of the guest, in units of R T, is then

        mu = f(y) - l^2 div(grad y),

    which is not a function of the composition alone: it is a field of its
    own, the transport of the guest runs along its gradient, and a reaction
    takes its value at the interface. The composition has no gradient along
    the normal on the boundary of the phase.

    Its parameters are the interaction parameter of the lattice gas, which
    separates into two phases below -2, and the gradient length, which sets
    the width of the interface between them: about l for an interaction
    parameter of -4.5. A mesh has to resolve that width. With an interaction
    parameter above -2 there is one phase, and as l tends to zero the law
    tends to :class:`LatticeGas`.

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

    @property
    def filler(self):
        return self.host

    @property
    def carries_volume(self):
        return (self.host,)


@dataclass(frozen=True)
class MeasuredMixing(Mixing):
    """A guest on the sites of a host, with the free energy of mixing that a
    measurement gives: the open-circuit potential U of the phase against a
    fixed reference, as a function of the fraction y of the sites that are
    filled, which measures the chemical potential of the guest,

        f(y) = -F (U(y) - U(1/2)) / (R T).

    It is a free energy of mixing given as a curve, where the other laws give
    a formula, and it is used like them: in the driving forces of the
    reactions and in the thermodynamic factor of the transport. Its parameter
    is the curve, "... open-circuit potential [V]".

    Two things are assumed, as for any guest on a lattice. The host has a
    given number of sites, so the phase still needs its maximum concentration.
    And the curve falls with y, which is the stability of the phase.

    The curve gives the mixing alone. Its level, U(1/2), is not a property of
    the phase: it depends on the reference that the potential was measured
    against, and belongs in the Gibbs energies of the reactions of the guest.
    For guest|phase >> ion|electrolyte + e-|phase, with the potential measured
    against the metal of the guest in an electrolyte whose ion has the
    logarithm of activity f_ref, that energy is F U(1/2) / (R T) - f_ref in
    units of R T.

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

    @property
    def filler(self):
        return self.host

    @property
    def carries_volume(self):
        return (self.host,)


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

    @property
    def filler(self):
        return self.host

    @property
    def carries_volume(self):
        return (self.host,)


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

    @property
    def filler(self):
        return self.solvent

    @property
    def carries_volume(self):
        return (self.solvent, self.cation, self.anion)


# Transport -----------------------------------------------------------------------


@dataclass(frozen=True)
class Transport(Law):
    """Slot ``transport``: the fluxes of the species of the phase. A phase may
    have several transport laws, and between them they must account for every
    one of its species, each once: a species either has a flux, or is the
    medium that others move through, or is stated not to move."""

    slot: ClassVar[str] = "transport"


@dataclass(frozen=True)
class Immobile(Transport):
    """The species does not move: it has no flux. This is the lattice of an
    active material, or the product that a layer is made of."""

    fixed: Species

    def __str__(self) -> str:
        return f"Immobile({self.fixed})"


@dataclass(frozen=True)
class LatticeDiffusion(Transport):
    """Diffusion of a species on a lattice, down the gradient of its chemical
    potential."""

    guest: Species

    def __str__(self) -> str:
        return f"LatticeDiffusion({self.guest})"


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
    number: an electrolyte, or a mixed conductor such as an SEI.

    Parameters
    ----------
    first, second
        The two carriers.
    medium
        The species they move through when it is a fluid, such as the solvent
        of an electrolyte. It has no law of its own: its flux is what the
        incompressibility of the phase leaves it. Carriers that move through a
        solid have no medium, and the solid is stated to be
        :class:`Immobile`.
    """

    first: Species
    second: Species
    medium: Species | None = None

    def __post_init__(self):
        super().__post_init__()
        for carrier in (self.first, self.second):
            if carrier.charge == 0:
                msg = f"TwoCarrierTransport needs charged species, not {carrier}"
                raise ValueError(msg)

    def __str__(self) -> str:
        medium = "" if self.medium is None else f", medium={self.medium}"
        return f"TwoCarrierTransport({self.first}, {self.second}{medium})"


# Kinetics ------------------------------------------------------------------------


@dataclass(frozen=True)
class Kinetics(Law):
    """Slot ``kinetics``: the rate of a reaction, given its driving force."""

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
class ForwardOnly(Kinetics):
    """The reaction runs only in the direction in which it is written, that of
    its ``>>``: write it the way it goes.

    Its rate is that of ``law`` while the driving force is forwards, and falls
    smoothly to zero where it would turn the reaction round. So the rate is
    still zero at equilibrium and never runs against its driving force: the
    reaction dissipates or stands still. (A Tafel law would not do: it keeps
    one branch of the rate, which runs forwards whatever the driving force.)

    Parameters
    ----------
    law
        The law the rate follows in the direction it runs.
    """

    law: Kinetics

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.law, Kinetics) or isinstance(
            self.law, ForwardOnly | Equilibrium
        ):
            msg = f"ForwardOnly needs a law for the rate, not {self.law!r}"
            raise TypeError(msg)

    def __str__(self) -> str:
        return f"ForwardOnly({self.law})"


# Volume --------------------------------------------------------------------------


@dataclass(frozen=True)
class Volume(Law):
    """Slot ``volume``: what a reaction does to the volume of the phases it is
    between."""

    slot: ClassVar[str] = "volume"


@dataclass(frozen=True)
class VolumeConserving(Volume):
    """The reaction moves volume from one phase to the other and makes none:
    a layer grows by what the pores lose, and nothing has to flow.

    This is exact when what the reaction makes takes the volume of what it
    uses or, as a reaction conserves mass, has its density. Otherwise the
    difference would push the fluid, and to say that the reaction conserves
    volume is to neglect that flow. SEI 2 does so for the formation of the
    layer: it takes the volume of the layer from the electrolyte (Eq. 68) and
    neglects the barycentric velocity that this gives the electrolyte, which
    "only moves lithium from place to place" (Section 2.3).

    A reaction that did not conserve volume would need a law for the flow of
    the fluid, which no model has at present."""
