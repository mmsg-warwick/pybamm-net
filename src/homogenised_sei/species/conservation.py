"""Generic conservation laws, generated from phase declarations."""

from dataclasses import dataclass, field
from typing import Any

import pybamm

from ..geometry import Domain
from .declarations import Phase


@dataclass(frozen=True)
class Balance:
    """Mass balance of the mobile species of a phase in one domain,

        d/dt (eps c_ref y) + div N = source,

    with the occupancy y as unknown. The flux comes from the layers above; this
    class only knows the structure of the balance.

    The volume fraction and the site concentration are taken constant in time.

    Parameters
    ----------
    phase, domain
        What is conserved, and where.
    occupancy
        The unknown y = c / c_ref.
    flux
        Molar flux N [mol.m-2.s-1], an expression in the unknowns.
    site_concentration
        Concentration c_ref that makes y an occupancy [mol.m-3]: c_max in the
        active material, c_tot in the SEI and the electrolyte.
    volume_fraction
        Volume fraction eps of the phase.
    source
        Volumetric production [mol.m-3.s-1].
    boundary_conditions
        Boundary conditions on y, in PyBaMM form.
    """

    phase: Phase
    domain: Domain
    occupancy: pybamm.Variable
    flux: pybamm.Symbol
    site_concentration: Any
    volume_fraction: Any = 1.0
    source: Any = 0.0
    boundary_conditions: dict = field(default_factory=dict)

    @property
    def storage(self):
        """Moles per unit volume of domain and unit occupancy, eps c_ref."""
        return self.volume_fraction * self.site_concentration

    @property
    def rhs(self) -> pybamm.Symbol:
        """Right-hand side of dy/dt."""
        return (self.source - pybamm.div(self.flux)) / self.storage

    @property
    def amount(self) -> pybamm.Symbol:
        """Moles of the mobile species in the domain, per unit cross-section
        [mol.m-2]."""
        return pybamm.Integral(
            self.storage * self.occupancy, self.domain.spatial_variable
        )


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
        return {
            balance.occupancy: balance.boundary_conditions
            for balance in self
            if balance.boundary_conditions
        }

    def total(self, phase: Phase) -> pybamm.Symbol:
        """Moles of the mobile species of ``phase`` over all its domains, per
        unit cross-section [mol.m-2]; a conservation diagnostic."""
        amounts = [b.amount for b in self if b.phase.name == phase.name]
        if not amounts:
            msg = f"No balance has been declared for phase {phase.name!r}"
            raise KeyError(msg)
        total = amounts[0]
        for amount in amounts[1:]:
            total = total + amount
        return total
