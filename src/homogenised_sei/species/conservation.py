"""Generic conservation laws, generated from phase declarations."""

from dataclasses import dataclass, field
from typing import Any

import pybamm

from ..geometry import Domain, Scale
from .declarations import Phase
from .homogenisation import SIDES, Exchange, homogenise


@dataclass(frozen=True)
class Balance:
    """Mass balance of the mobile species of a phase in one domain,

        d/dt (eps c_ref y) + div N = source,    N = -K grad y + N_drift,

    with the occupancy y as unknown. The coefficient K and the drift (the part
    of the flux that is not along the gradient of y, such as migration) come
    from the layers above; this class only knows the structure of the balance.

    The sources and the boundary conditions are generated from the exchanges of
    the phase with its interfaces, by the homogenisation rule, and from the
    fluxes through the ends of the domain. A boundary without either is closed.

    A microscale balance is written per unit volume of its own phase, so the
    volume fraction does not enter it; it enters the amount per unit volume of
    electrode. The site concentration is constant in time.

    The volume fraction of a macroscale balance may change in time, as that of
    an electrolyte whose pore is being filled. It is then an expression in the
    unknowns, and its rate has to be given too, since d(eps y)/dt has the term
    y d(eps)/dt:

        eps c_ref dy/dt = source - div N - c_ref y d(eps)/dt.

    The last term is what the phase gains in concentration by losing volume. No
    separate source is needed for it, and the amount eps c_ref y is conserved.

    Parameters
    ----------
    phase, domain
        What is conserved, and where. Their scales must agree.
    occupancy
        The unknown y = c / c_ref.
    gradient_coefficient
        The coefficient K of the flux [mol.m-1.s-1], a number or an expression
        in the unknowns.
    site_concentration
        Concentration c_ref that makes y an occupancy [mol.m-3]: c_max in the
        active material, c_tot in the SEI and the electrolyte.
    volume_fraction
        Volume fraction eps of the phase in the electrode.
    volume_fraction_rate
        Its rate of change d(eps)/dt [s-1], if it changes: the expression that
        the model uses for it, which must be the time derivative of
        ``volume_fraction`` along the solution. Macroscale balances only.
    exchanges
        Exchanges of the mobile species through the interfaces of the phase.
    boundary_fluxes
        Outward flux N.n [mol.m-2.s-1] through the "left" and "right" ends of
        the domain, for ends that are not interfaces of the phase.
    source
        Any other volumetric production [mol.m-3.s-1].
    drift
        Part of the flux that is not along the gradient of y [mol.m-2.s-1].
    boundary_drifts
        Outward normal component of the drift on the "left" and "right" ends
        of the domain [mol.m-2.s-1]; zero where not given. It is needed only on
        an end with a flux: there the drift carries part of the flux, and the
        gradient of y the rest.
    """

    phase: Phase
    domain: Domain
    occupancy: pybamm.Symbol
    gradient_coefficient: Any
    site_concentration: Any
    volume_fraction: Any = 1.0
    exchanges: tuple[Exchange, ...] = ()
    boundary_fluxes: dict = field(default_factory=dict)
    source: Any = 0.0
    drift: Any = None
    boundary_drifts: dict = field(default_factory=dict)
    volume_fraction_rate: Any = None

    def __post_init__(self):
        object.__setattr__(self, "exchanges", tuple(self.exchanges))
        if self.phase.scale is not self.domain.scale:
            msg = (
                f"Phase {self.phase.name!r} is {self.phase.scale.value}scale but "
                f"domain {self.domain.name!r} is {self.domain.scale.value}scale"
            )
            raise ValueError(msg)
        if self.volume_fraction_rate is not None and (
            self.phase.scale is not Scale.MACRO
        ):
            msg = (
                "volume_fraction_rate is for macroscale balances: a microscale "
                "balance is written per unit volume of its own phase"
            )
            raise ValueError(msg)
        for name in ("boundary_fluxes", "boundary_drifts"):
            unknown = set(getattr(self, name)) - set(SIDES)
            if unknown:
                msg = f"{name} has keys {sorted(unknown)}; use {SIDES}"
                raise ValueError(msg)
        exchanged, through_interfaces = homogenise(self.phase, self.exchanges)
        twice = set(through_interfaces) & set(self.boundary_fluxes)
        if twice:
            msg = f"Flux through the {sorted(twice)} boundary is given twice"
            raise ValueError(msg)
        object.__setattr__(self, "_exchanged", exchanged)
        object.__setattr__(
            self, "_outward_fluxes", {**self.boundary_fluxes, **through_interfaces}
        )

    @property
    def flux(self) -> pybamm.Symbol:
        """Molar flux N = -K grad y + N_drift [mol.m-2.s-1]."""
        flux = -self.gradient_coefficient * pybamm.grad(self.occupancy)
        return flux if self.drift is None else flux + self.drift

    @property
    def rhs(self) -> pybamm.Symbol:
        """Right-hand side of dy/dt."""
        production = self.source + self._exchanged - pybamm.div(self.flux)
        if self._storage_rate is not None:
            production = production - self.occupancy * self._storage_rate
        return production / self._storage

    @property
    def _storage(self):
        """Coefficient w of the stored amount w y, per unit volume of what the
        balance is written for."""
        if self.phase.scale is Scale.MACRO:
            return self.volume_fraction * self.site_concentration
        return self.site_concentration

    @property
    def _storage_rate(self):
        """dw/dt, or None if the storage does not change."""
        if self.volume_fraction_rate is None:
            return None
        return self.volume_fraction_rate * self.site_concentration

    @property
    def boundary_conditions(self) -> dict[str, tuple]:
        """Boundary conditions on y, in PyBaMM form, that impose the fluxes."""
        return _flux_conditions(
            self.gradient_coefficient, self._outward_fluxes, self.boundary_drifts
        )

    @property
    def density(self) -> pybamm.Symbol:
        """Moles of the mobile species per unit volume of electrode [mol.m-3];
        for a microscale balance, with y averaged over the microscale domain."""
        y = self.occupancy
        if self.phase.scale is Scale.MICRO:
            coordinate = self.domain.spatial_variable
            y = pybamm.Integral(y, coordinate) / pybamm.Integral(
                pybamm.ones_like(y), coordinate
            )
        return self.volume_fraction * self.site_concentration * y

    @property
    def amount(self) -> pybamm.Symbol:
        """Moles of the mobile species in the macroscale domain, per unit
        cross-section [mol.m-2]."""
        macro = self.domain if self.domain.parent is None else self.domain.parent
        if macro.scale is not Scale.MACRO:
            msg = (
                f"Domain {self.domain.name!r} has no macroscale domain to "
                "integrate over; use density"
            )
            raise ValueError(msg)
        return pybamm.Integral(self.density, macro.spatial_variable)


def _flux_conditions(coefficient, outward_fluxes, boundary_drifts) -> dict:
    """Neumann conditions on u that impose N.n = J for N = -K grad u + N_drift.

    N.n = J means du/dn = -(J - N_drift.n) / K. For this to hold in the
    discrete equations, K has to be the value that the finite-volume scheme
    uses on the boundary: K extrapolated to it, and not K at the extrapolated
    unknown. With the latter the flux that enters is not J when K depends on
    the unknowns, and the species is not conserved.
    """
    conditions = {}
    for side in SIDES:
        outward_flux = outward_fluxes.get(side)
        if outward_flux is None:
            conditions[side] = (pybamm.Scalar(0), "Neumann")
            continue
        if isinstance(coefficient, pybamm.Symbol) and coefficient.domain:
            boundary_coefficient = pybamm.BoundaryValue(coefficient, side)
        else:
            boundary_coefficient = coefficient
        # PyBaMM takes the derivative along the coordinate: the outward normal
        # is against it on the left.
        sign = 1 if side == "left" else -1
        diffusive = outward_flux - boundary_drifts.get(side, 0.0)
        conditions[side] = (sign * diffusive / boundary_coefficient, "Neumann")
    return conditions


@dataclass(frozen=True)
class ChargeBalance:
    """Charge balance of a phase in one domain,

        div i = source,    i = -sigma grad phi + i_drift,

    an algebraic equation for the potential phi. It has the structure of
    :class:`Balance` without storage, and its sources and boundary conditions
    are generated by the same homogenisation rule, from the current densities
    that leave the phase through its interfaces.

    Parameters
    ----------
    phase, domain
        Whose charge is conserved, and where. The scale of the current of the
        phase must be that of the domain.
    potential
        The unknown phi [V].
    conductivity
        The coefficient sigma of the current density [S.m-1].
    exchanges
        Exchanges whose ``outward_flux`` is the current density leaving the
        phase through an interface [A.m-2].
    boundary_currents
        Outward current density i.n [A.m-2] through the "left" and "right" ends
        of the domain. An end without a current or a potential is insulated.
    boundary_potentials
        Potential [V] imposed on an end of the domain.
    drift
        Part of the current density that is not along the gradient of phi, such
        as the diffusion current of an electrolyte [A.m-2].
    boundary_drifts
        Outward normal component of the drift on the ends of the domain; zero
        where not given.
    """

    phase: Phase
    domain: Domain
    potential: pybamm.Symbol
    conductivity: Any
    exchanges: tuple[Exchange, ...] = ()
    boundary_currents: dict = field(default_factory=dict)
    boundary_potentials: dict = field(default_factory=dict)
    drift: Any = None
    boundary_drifts: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "exchanges", tuple(self.exchanges))
        if self.phase.charge_scale is not self.domain.scale:
            msg = (
                f"The current of phase {self.phase.name!r} is "
                f"{self.phase.charge_scale.value}scale but domain "
                f"{self.domain.name!r} is {self.domain.scale.value}scale"
            )
            raise ValueError(msg)
        for name in ("boundary_currents", "boundary_potentials", "boundary_drifts"):
            unknown = set(getattr(self, name)) - set(SIDES)
            if unknown:
                msg = f"{name} has keys {sorted(unknown)}; use {SIDES}"
                raise ValueError(msg)
        exchanged, through_interfaces = homogenise(
            self.phase, self.exchanges, charge=True
        )
        outward = {**self.boundary_currents, **through_interfaces}
        twice = set(through_interfaces) & set(self.boundary_currents) | set(
            outward
        ) & set(self.boundary_potentials)
        if twice:
            msg = f"The {sorted(twice)} boundary has more than one condition"
            raise ValueError(msg)
        object.__setattr__(self, "_exchanged", exchanged)
        object.__setattr__(self, "_outward_currents", outward)

    @property
    def current(self) -> pybamm.Symbol:
        """Current density i = -sigma grad phi + i_drift [A.m-2]."""
        current = -self.conductivity * pybamm.grad(self.potential)
        return current if self.drift is None else current + self.drift

    @property
    def algebraic(self) -> pybamm.Symbol:
        """Residual div i - source of the equation for phi."""
        return pybamm.div(self.current) - self._exchanged

    @property
    def boundary_conditions(self) -> dict[str, tuple]:
        """Boundary conditions on phi, in PyBaMM form."""
        conditions = _flux_conditions(
            self.conductivity, self._outward_currents, self.boundary_drifts
        )
        for side, value in self.boundary_potentials.items():
            conditions[side] = (value, "Dirichlet")
        return conditions


class Conservation:
    """The balances of a model, stored per phase and domain."""

    def __init__(self):
        self._balances: dict[tuple[str, str], Balance] = {}
        self._charge_balances: dict[tuple[str, str], ChargeBalance] = {}

    def add(self, balance: Balance) -> Balance:
        """Store a balance; a phase has one balance per domain."""
        key = (balance.phase.name, balance.domain.name)
        if key in self._balances:
            msg = f"Phase {key[0]!r} already has a balance in domain {key[1]!r}"
            raise ValueError(msg)
        self._balances[key] = balance
        return balance

    def add_charge(self, balance: ChargeBalance) -> ChargeBalance:
        """Store a charge balance; a phase has one per domain."""
        key = (balance.phase.name, balance.domain.name)
        if key in self._charge_balances:
            msg = f"Phase {key[0]!r} already has a charge balance in {key[1]!r}"
            raise ValueError(msg)
        self._charge_balances[key] = balance
        return balance

    def __getitem__(self, key: tuple[Phase, Domain]) -> Balance:
        phase, domain = key
        return self._balances[phase.name, domain.name]

    def __iter__(self):
        return iter(self._balances.values())

    def __len__(self) -> int:
        return len(self._balances)

    @property
    def rhs(self) -> dict[pybamm.Variable, pybamm.Symbol]:
        """The generated equations, ready for ``model.rhs``."""
        return {balance.occupancy: balance.rhs for balance in self}

    @property
    def algebraic(self) -> dict[pybamm.Symbol, pybamm.Symbol]:
        """The generated charge balances, ready for ``model.algebraic``."""
        return {b.potential: b.algebraic for b in self._charge_balances.values()}

    @property
    def boundary_conditions(self) -> dict[pybamm.Symbol, dict]:
        """The boundary conditions, ready for ``model.boundary_conditions``."""
        conditions = {b.occupancy: b.boundary_conditions for b in self}
        for balance in self._charge_balances.values():
            conditions[balance.potential] = balance.boundary_conditions
        return conditions

    def total(self, *phases: Phase) -> pybamm.Symbol:
        """Moles of the mobile species of the given phases over all their
        domains, per unit cross-section [mol.m-2]; a conservation diagnostic."""
        names = {phase.name for phase in phases}
        amounts = [b.amount for b in self if b.phase.name in names]
        if not amounts:
            msg = f"No balance has been declared for {sorted(names)}"
            raise KeyError(msg)
        total = amounts[0]
        for amount in amounts[1:]:
            total = total + amount
        return total
