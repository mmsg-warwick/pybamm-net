"""Interfacial reactions as data (SEI 2, Eqs. 15-18 and Table 2)."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..constitutive.thermodynamics import F, R
from ..species import Phase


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


@dataclass(frozen=True)
class Reaction:
    """A reaction on the interface between two phases, written in the reduction
    direction; its current density j is anodic-positive.

    Parameters
    ----------
    name
        Name of the reaction.
    reactants, products
        Phases whose mobile lithium species the reaction consumes and produces,
        when it runs in the reduction direction.
    potential_difference
        The two phases (a, b) whose potentials drive the reaction, as
        delta phi = phi_a - phi_b. A positive j is a current from a to b.
    """

    name: str
    reactants: tuple[Phase, ...]
    products: tuple[Phase, ...]
    potential_difference: tuple[Phase, Phase]

    def __post_init__(self):
        object.__setattr__(self, "reactants", tuple(self.reactants))
        object.__setattr__(self, "products", tuple(self.products))
        object.__setattr__(
            self, "potential_difference", tuple(self.potential_difference)
        )

    def mixing_term(self, f: Mapping[str, Any]):
        """Theta: the mixing functions of the reactants minus those of the
        products, each given under the name of its phase."""
        theta = 0.0
        for phase in self.reactants:
            theta = theta + f[phase.name]
        for phase in self.products:
            theta = theta - f[phase.name]
        return theta

    def equilibrium_potential(self, delta_g, f: Mapping[str, Any], T):
        """U = (R T / F) (-delta_g + Theta) [V], Eq. (18)."""
        return R * T / F * (-delta_g + self.mixing_term(f))

    def overpotential(self, phi: Mapping[str, Any], U):
        """eta = delta phi - U [V], with the potentials given under the names
        of their phases."""
        a, b = self.potential_difference
        return phi[a.name] - phi[b.name] - U

    def potential_across(self, phase: Phase, phi, U):
        """Potential of the other phase when the reaction is at equilibrium
        and ``phase`` is at ``phi``. Walking a chain of reactions with this
        gives consistent initial potentials."""
        a, b = self.potential_difference
        if phase == a:
            return phi - U
        if phase == b:
            return phi + U
        msg = f"Reaction {self.name!r} is not driven by phase {phase.name!r}"
        raise ValueError(msg)

    def outward_flux(self, phase: Phase, j):
        """Molar flux of the mobile species leaving ``phase`` through the
        interface [mol.m-2.s-1] (Eqs. 16 and 19): the reaction runs at the rate
        -j / F in the reduction direction."""
        count = self.products.count(phase) - self.reactants.count(phase)
        if count == 0:
            msg = f"Reaction {self.name!r} does not exchange with {phase.name!r}"
            raise ValueError(msg)
        return count * j / F

    def outward_current(self, phase: Phase, j):
        """Current density leaving ``phase`` through the interface [A.m-2]."""
        a, b = self.potential_difference
        if phase == a:
            return j
        if phase == b:
            return -j
        msg = f"Reaction {self.name!r} is not driven by phase {phase.name!r}"
        raise ValueError(msg)
