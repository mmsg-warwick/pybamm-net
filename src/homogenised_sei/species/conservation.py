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
    electrode. The volume fraction and the site concentration are taken constant
    in time.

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
    occupancy: pybamm.Variable
    gradient_coefficient: Any
    site_concentration: Any
    volume_fraction: Any = 1.0
    exchanges: tuple[Exchange, ...] = ()
    boundary_fluxes: dict = field(default_factory=dict)
    source: Any = 0.0
    drift: Any = None
    boundary_drifts: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "exchanges", tuple(self.exchanges))
        if self.phase.scale is not self.domain.scale:
            msg = (
                f"Phase {self.phase.name!r} is {self.phase.scale.value}scale but "
                f"domain {self.domain.name!r} is {self.domain.scale.value}scale"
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
        storage = self.site_concentration
        if self.phase.scale is Scale.MACRO:
            storage = self.volume_fraction * storage
        return (self.source + self._exchanged - pybamm.div(self.flux)) / storage

    @property
    def boundary_conditions(self) -> dict[str, tuple]:
        """Boundary conditions on y, in PyBaMM form, that impose the fluxes.

        N.n = J means dy/dn = -(J - N_drift.n) / K. For this to hold in the discrete
        equations, K has to be the value that the finite-volume scheme uses on
        the boundary: K extrapolated to it, and not K at the extrapolated
        occupancy. With the latter the flux that enters is not J when K depends
        on y, and the species is not conserved.
        """
        K = self.gradient_coefficient
        conditions = {}
        for side in SIDES:
            outward_flux = self._outward_fluxes.get(side)
            if outward_flux is None:
                conditions[side] = (pybamm.Scalar(0), "Neumann")
                continue
            if isinstance(K, pybamm.Symbol) and K.domain:
                K_boundary = pybamm.BoundaryValue(K, side)
            else:
                K_boundary = K
            # PyBaMM takes the derivative along the coordinate: the outward
            # normal is against it on the left.
            sign = 1 if side == "left" else -1
            diffusive = outward_flux - self.boundary_drifts.get(side, 0.0)
            conditions[side] = (sign * diffusive / K_boundary, "Neumann")
        return conditions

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


class Conservation:
    """The balances of a model, stored per phase and domain."""

    def __init__(self):
        self._balances: dict[tuple[str, str], Balance] = {}

    def add(self, balance: Balance) -> Balance:
        """Store a balance; a phase has one balance per domain."""
        key = (balance.phase.name, balance.domain.name)
        if key in self._balances:
            msg = f"Phase {key[0]!r} already has a balance in domain {key[1]!r}"
            raise ValueError(msg)
        self._balances[key] = balance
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
    def boundary_conditions(self) -> dict[pybamm.Variable, dict]:
        """The boundary conditions, ready for ``model.boundary_conditions``."""
        return {balance.occupancy: balance.boundary_conditions for balance in self}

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
