"""Interfacial reactions as data (SEI 2, Eqs. 15-18 and Table 2)."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..constitutive import MixingFunction
from ..constitutive.thermodynamics import F, R
from ..species import Phase, Species


def gibbs_energy_from_ocp(U_ref, f_e_ref, T):
    """Dimensionless Gibbs energy of an intercalation reaction whose active
    material has the mixing function of :func:`from_ocp`.

    An open-circuit potential U(y) is measured against lithium in an
    electrolyte of some reference composition, where Eq. (18) reads
    U = (R T / F) (-delta_g + f_e_ref - f_s(y)). With f_s from ``from_ocp``,
    which vanishes at the stoichiometry where U = ``U_ref``,

        delta_g = f_e_ref - F U_ref / (R T).

    Parameters
    ----------
    U_ref
        Open-circuit potential at the reference stoichiometry of the mixing
        function [V]; its ``U_ref``.
    f_e_ref
        Mixing function of the electrolyte at the composition against which the
        open-circuit potential was measured.
    T
        Temperature [K].
    """
    return f_e_ref - F * U_ref / (R * T)


def log_activities(
    phase: Phase, mixing: MixingFunction, y, chemical_potential=None
) -> dict[str, Any]:
    """Logarithm of the activity of each species of ``phase`` at occupancy
    ``y``, under the name of the species: what a reaction needs to know about
    the phase.

    The species that share the occupancy of the phase, the mobile one and those
    tied to it by electroneutrality, have the mixing function f(y). Any other
    has what the mixing function declares for it in ``species_log_activities``
    and zero otherwise: electrons in an active material, a solid product.

    In a phase whose chemical potential is not its mixing function alone, as
    in a material with a gradient energy, the species that share the occupancy
    have that potential instead: give it as ``chemical_potential``, in units
    of R T and at the interface. Where it is f(y), nothing changes.
    """
    declared = mixing.species_log_activities(y)
    of_shared = mixing.f(y) if chemical_potential is None else chemical_potential
    shared = {species.name: of_shared for species in phase.reduced}
    return {species.name: 0.0 for species in phase.species} | declared | shared


@dataclass(frozen=True)
class Reaction:
    """A reaction on the interface between two phases,

        sum_i nu_i A_i = 0,

    with each A_i a species in a phase and nu_i negative on the left-hand side
    and positive on the right. It may be written in either direction: the
    charges of the species say how it couples to the current, and the Gibbs
    energy given to :meth:`equilibrium_potential` is that of the reaction as
    written.

    Parameters
    ----------
    name
        Name of the reaction.
    stoichiometry
        The coefficient nu of each (species, phase).
    current
        The two phases (a, b) between which the reaction moves charge. The
        current density j of the reaction is positive from a to b, and it is
        driven by delta phi = phi_a - phi_b. In this library a is the phase on
        the side of the active material, so that j is anodic-positive.
    """

    name: str
    stoichiometry: tuple[tuple[Species, Phase, int], ...]
    current: tuple[Phase, Phase]

    def __post_init__(self):
        stoichiometry = self.stoichiometry
        if isinstance(stoichiometry, Mapping):
            stoichiometry = tuple(
                (species, phase, nu) for (species, phase), nu in stoichiometry.items()
            )
        stoichiometry = tuple(tuple(term) for term in stoichiometry)
        object.__setattr__(self, "stoichiometry", stoichiometry)
        object.__setattr__(self, "current", tuple(self.current))
        if len(self.current) != 2 or self.current[0] == self.current[1]:
            msg = f"Reaction {self.name!r} needs two different phases for its current"
            raise ValueError(msg)
        if len({(species, phase) for species, phase, _ in stoichiometry}) != len(
            stoichiometry
        ):
            msg = f"Reaction {self.name!r} lists a species of a phase twice"
            raise ValueError(msg)
        gained: dict[Phase, int] = {}
        for species, phase, nu in stoichiometry:
            if species not in phase.species:
                msg = (
                    f"Reaction {self.name!r}: {species.name!r} is not a species "
                    f"of phase {phase.name!r}"
                )
                raise ValueError(msg)
            gained[phase] = gained.get(phase, 0) + nu * species.charge
        if sum(gained.values()) != 0:
            msg = (
                f"Reaction {self.name!r} does not conserve charge: it creates "
                f"{sum(gained.values()):+d}"
            )
            raise ValueError(msg)
        a, b = self.current
        elsewhere = [p.name for p, q in gained.items() if q != 0 and p not in (a, b)]
        if elsewhere or gained.get(a, 0) == 0:
            msg = (
                f"Reaction {self.name!r} does not move charge between "
                f"{a.name!r} and {b.name!r} alone"
            )
            raise ValueError(msg)

    @classmethod
    def from_sides(cls, name: str, left, right, current) -> "Reaction":
        """A reaction with unit coefficients from its two sides, each a list of
        (species, phase): left <=> right."""
        stoichiometry = [(species, phase, -1) for species, phase in left]
        stoichiometry += [(species, phase, +1) for species, phase in right]
        return cls(name, tuple(stoichiometry), current)

    @property
    def phases(self) -> tuple[Phase, ...]:
        """The phases whose species take part."""
        return tuple(dict.fromkeys(phase for _, phase, _ in self.stoichiometry))

    @property
    def charge_number(self) -> int:
        """Charge that the first phase of ``current`` gains each time the
        reaction runs as written, in units of F. A positive current density j
        therefore runs the reaction at the rate -j / (charge_number F)."""
        a = self.current[0]
        return sum(
            nu * species.charge
            for species, phase, nu in self.stoichiometry
            if phase == a
        )

    def mixing_term(self, f: Mapping[str, Any]):
        """Theta = -sum_i nu_i ln a_i: the left-hand side minus the right.

        ``f`` holds, under the name of each phase, either the logarithms of the
        activities of its species by name, as :func:`log_activities` gives
        them, or the mixing function f(y) of the phase alone, which is then
        taken for the species that share its occupancy and zero for the rest.
        """
        theta = 0.0
        for species, phase, nu in self.stoichiometry:
            of_phase = f[phase.name]
            if isinstance(of_phase, Mapping):
                term = of_phase[species.name]
            elif species in phase.reduced:
                term = of_phase
            else:
                continue
            theta = theta - nu * term
        return theta

    def equilibrium_potential(self, delta_g, f: Mapping[str, Any], T):
        """U = (R T / (n F)) (-delta_g + Theta) [V], with n the charge number:
        Eq. (18) for n = 1. ``delta_g`` is the Gibbs energy of the reaction as
        written, in units of R T."""
        return R * T / (self.charge_number * F) * (-delta_g + self.mixing_term(f))

    def overpotential(self, phi: Mapping[str, Any], U):
        """eta = delta phi - U [V], with the potentials given under the names
        of their phases."""
        a, b = self.current
        return phi[a.name] - phi[b.name] - U

    def potential_across(self, phase: Phase, phi, U):
        """Potential of the other phase when the reaction is at equilibrium
        and ``phase`` is at ``phi``. Walking a chain of reactions with this
        gives consistent initial potentials, and it is the whole of a reaction
        that is fast enough to stay at equilibrium."""
        a, b = self.current
        if phase == a:
            return phi - U
        if phase == b:
            return phi + U
        msg = f"Reaction {self.name!r} is not driven by phase {phase.name!r}"
        raise ValueError(msg)

    def rate(self, j):
        """Rate at which the reaction runs as written, per unit interface area
        [mol.m-2.s-1], for a current density j: -j / (charge_number F)."""
        return -j / (self.charge_number * F)

    def production(self, species, phase: Phase, j):
        """Moles of ``species`` of ``phase`` made per unit interface area and
        time [mol.m-2.s-1]: its coefficient times the rate. This is how a
        reaction feeds a species that is not the mobile one of its phase, such
        as the product that an SEI is made of."""
        count = sum(
            nu
            for of_species, of_phase, nu in self.stoichiometry
            if of_phase == phase and of_species == species
        )
        if count == 0:
            msg = f"Reaction {self.name!r} has no {species.name!r} in {phase.name!r}"
            raise ValueError(msg)
        return count * self.rate(j)

    def outward_flux(self, phase: Phase, j):
        """Molar flux of the mobile species leaving ``phase`` through the
        interface [mol.m-2.s-1] (Eqs. 16 and 19)."""
        count = sum(
            nu
            for species, of_phase, nu in self.stoichiometry
            if of_phase == phase and species == phase.mobile
        )
        if count == 0:
            msg = f"Reaction {self.name!r} does not exchange with {phase.name!r}"
            raise ValueError(msg)
        return count * j / (self.charge_number * F)

    def outward_current(self, phase: Phase, j):
        """Current density leaving ``phase`` through the interface [A.m-2]."""
        a, b = self.current
        if phase == a:
            return j
        if phase == b:
            return -j
        msg = f"Reaction {self.name!r} is not driven by phase {phase.name!r}"
        raise ValueError(msg)
