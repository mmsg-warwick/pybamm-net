"""Generic conservation laws, generated from phase declarations."""

from dataclasses import dataclass, field
from typing import Any

import pybamm

from ..geometry import Domain, Scale, Shell
from .declarations import Phase, Species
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

    On a :class:`~pybamm_net.geometry.Shell`, given in place of the domain,
    the balance is written on the fixed coordinate of the shell, with its
    metric and the motion of its grid. Everything is still given as on any
    domain: K, the drift, the sources and the fluxes are the physical ones, and
    a flux through a face is the flux relative to that face.

    Parameters
    ----------
    phase, domain
        What is conserved, and where: a domain or a shell. Their scales must
        agree.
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
        Write it as the finite-volume scheme evaluates the drift there, with
        its coefficient extrapolated to the end (pybamm.BoundaryValue of the
        coefficient) and not the coefficient at the value of y on the end;
        otherwise the flux through the end is not the one given.
        A drift without divergence, such as migration in a layer that stores
        no charge, can be left out of ``drift`` and given here alone.
    """

    phase: Phase
    domain: Domain | Shell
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
        shell = self.domain if isinstance(self.domain, Shell) else None
        object.__setattr__(self, "shell", shell)
        if shell is not None:
            object.__setattr__(self, "domain", shell.domain)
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
        if self.shell is not None:
            flux = self.shell.per_thickness(flux)
        return flux if self.drift is None else flux + self.drift

    @property
    def rhs(self) -> pybamm.Symbol:
        """Right-hand side of dy/dt."""
        if self.shell is not None:
            return self._shell_rhs
        production = self.source + self._exchanged - pybamm.div(self.flux)
        if self._storage_rate is not None:
            production = production - self.occupancy * self._storage_rate
        return production / self._storage

    @property
    def _shell_rhs(self) -> pybamm.Symbol:
        """d(w c)/dt = -d/dxi [a (N - xi dL/dt c)] + w S, solved for dy/dt."""
        shell, y = self.shell, self.occupancy
        through = self.flux * shell.area_ratio_edges
        production = shell.weight * self.source - pybamm.div(through)
        if shell.grows:
            # what is stored crosses the grid, and the cells change volume
            speed = shell.xi_edges * shell.on_edges(shell.thickness_rate)
            carried = (speed * shell.area_ratio_edges) * (self.site_concentration * y)
            production = (
                production
                + pybamm.div(carried)
                - self.site_concentration * y * shell.weight_rate
            )
        return production / (shell.weight * self.site_concentration)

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
        if self.shell is None:
            return _flux_conditions(
                self.gradient_coefficient, self._outward_fluxes, self.boundary_drifts
            )
        # A flux is given relative to its face. The outer face moves, so the
        # physical flux there is that plus what the face sweeps up, also when
        # the face is closed.
        shell, fluxes = self.shell, dict(self._outward_fluxes)
        if shell.grows:
            at_face = pybamm.BoundaryValue(self.occupancy, "right")
            swept = shell.thickness_rate * self.site_concentration * at_face
            fluxes["right"] = fluxes.get("right", 0.0) + swept
        return _flux_conditions(
            self.gradient_coefficient,
            fluxes,
            self.boundary_drifts,
            stretch=shell.thickness,
        )

    @property
    def density(self) -> pybamm.Symbol:
        """Moles of the mobile species per unit volume of electrode [mol.m-3];
        for a microscale balance, with y averaged over the microscale domain."""
        y = self.occupancy
        if self.shell is not None:
            if self.shell.specific_area is None:
                msg = "The shell needs a specific_area to give a density"
                raise ValueError(msg)
            stored = self.shell.integral(self.site_concentration * y)
            return self.shell.specific_area * stored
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


@dataclass(frozen=True, kw_only=True)
class PotentialBalance(Balance):
    """Mass balance whose flux is driven by the gradient of a potential that
    is an unknown of its own,

        d/dt (eps c_ref y) + div N = source,    N = -M grad mu + N_drift,
        mu = potential_law,

    with the occupancy y and the potential mu as unknowns: a differential
    equation for y and an algebraic one for mu, a field on the same domain.

    This is the form to use when the potential is not a function of y alone,
    as the chemical potential of a material that changes phase, which has the
    Laplacian of y in it. Written along the gradient of y, as in
    :class:`Balance`, the flux of such a material runs backwards where the
    thermodynamic factor is negative.

    It takes the arguments of :class:`Balance`, with ``gradient_coefficient``
    now the coefficient M of -grad mu [mol.m-1.s-1 for a dimensionless mu]. The
    fluxes through the boundaries are imposed on the gradient of mu, with M
    extrapolated to the boundary. The gradient of y is zero on both ends: the
    natural condition of a law with a gradient energy, and without effect on
    a law that has no derivative of y.

    Parameters
    ----------
    potential
        The unknown mu.
    potential_law
        What mu equals: an expression in y, which may have derivatives of y.
    """

    potential: pybamm.Symbol
    potential_law: Any

    def __post_init__(self):
        super().__post_init__()
        if self.shell is not None or self.volume_fraction_rate is not None:
            msg = (
                "A balance driven by a potential is written for a fixed domain "
                "and a volume fraction that does not change"
            )
            raise ValueError(msg)

    @property
    def flux(self) -> pybamm.Symbol:
        """Molar flux N = -M grad mu + N_drift [mol.m-2.s-1]."""
        flux = -self.gradient_coefficient * pybamm.grad(self.potential)
        return flux if self.drift is None else flux + self.drift

    @property
    def algebraic(self) -> pybamm.Symbol:
        """Residual mu - potential_law of the equation for mu."""
        return self.potential - self.potential_law

    @property
    def boundary_conditions(self) -> dict[str, tuple]:
        """Boundary conditions on y: no gradient along the normal."""
        return {side: (pybamm.Scalar(0), "Neumann") for side in SIDES}

    @property
    def potential_boundary_conditions(self) -> dict[str, tuple]:
        """Boundary conditions on mu, in PyBaMM form, that impose the fluxes."""
        return _flux_conditions(
            self.gradient_coefficient, self._outward_fluxes, self.boundary_drifts
        )


def _flux_conditions(
    coefficient, outward_fluxes, boundary_drifts, stretch=1.0, resistive=False
) -> dict:
    """Neumann conditions on u that impose N.n = J for N = -K grad u + N_drift.
    On a coordinate stretched by ``stretch``, where the physical gradient is
    that of the coordinate divided by it, the conditions are multiplied by it.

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
        if not (isinstance(coefficient, pybamm.Symbol) and coefficient.domain):
            boundary_coefficient = coefficient
        elif resistive:
            boundary_coefficient = 1 / pybamm.BoundaryValue(1 / coefficient, side)
        else:
            boundary_coefficient = pybamm.BoundaryValue(coefficient, side)
        # PyBaMM takes the derivative along the coordinate: the outward normal
        # is against it on the left.
        sign = 1 if side == "left" else -1
        diffusive = outward_flux - boundary_drifts.get(side, 0.0)
        gradient = sign * diffusive / boundary_coefficient
        conditions[side] = (gradient * stretch, "Neumann")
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
        Whose charge is conserved, and where: a domain or a shell. The scale of
        the current of the phase must be that of the domain. On a shell the
        balance is d/dxi (a i) = w source, with the physical current density i;
        the layer stores no charge, so the motion of its grid does not enter.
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
    resistive
        Write the current as -grad phi / (1 / sigma). Between cells nothing
        changes; on the ends of the domain the scheme then extrapolates the
        resistivity where it would extrapolate the conductivity. This is the
        better of the two where the conductivity falls towards an end, as that
        of an SEI does when its inner face runs out of lithium: the potential
        across such a layer was 9 mV off on ten cells with the conductivity
        extrapolated, and 0.2 mV with the resistivity.
    """

    phase: Phase
    domain: Domain | Shell
    potential: pybamm.Symbol
    conductivity: Any
    exchanges: tuple[Exchange, ...] = ()
    boundary_currents: dict = field(default_factory=dict)
    boundary_potentials: dict = field(default_factory=dict)
    drift: Any = None
    boundary_drifts: dict = field(default_factory=dict)
    resistive: bool = False

    def __post_init__(self):
        object.__setattr__(self, "exchanges", tuple(self.exchanges))
        shell = self.domain if isinstance(self.domain, Shell) else None
        object.__setattr__(self, "shell", shell)
        if shell is not None:
            object.__setattr__(self, "domain", shell.domain)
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
        if self.resistive:
            current = -pybamm.grad(self.potential) / (1 / self.conductivity)
        else:
            current = -self.conductivity * pybamm.grad(self.potential)
        if self.shell is not None:
            current = self.shell.per_thickness(current)
        return current if self.drift is None else current + self.drift

    @property
    def algebraic(self) -> pybamm.Symbol:
        """Residual div i - source of the equation for phi."""
        if self.shell is not None:
            through = self.current * self.shell.area_ratio_edges
            return pybamm.div(through) - self.shell.weight * self._exchanged
        return pybamm.div(self.current) - self._exchanged

    @property
    def boundary_conditions(self) -> dict[str, tuple]:
        """Boundary conditions on phi, in PyBaMM form."""
        conditions = _flux_conditions(
            self.conductivity,
            self._outward_currents,
            self.boundary_drifts,
            stretch=1.0 if self.shell is None else self.shell.thickness,
            resistive=self.resistive,
        )
        for side, value in self.boundary_potentials.items():
            conditions[side] = (value, "Dirichlet")
        return conditions


@dataclass(frozen=True)
class Deposit:
    """An immobile species that a layer is made of, such as the product of the
    SEI. It has no balance: a reaction makes it on the outer face of the layer,
    and that moves the face.

    Parameters
    ----------
    phase, species
        The phase of the layer and the species it is made of, which is not one
        of those that share the occupancy of the phase.
    molar_volume
        Volume of the layer per mole of the species [m3.mol-1].
    lithium_content
        Moles of lithium bound in a mole of the species.
    """

    phase: Phase
    species: Species
    molar_volume: Any
    lithium_content: Any = 1.0

    def __post_init__(self):
        if self.species not in self.phase.species:
            msg = f"{self.species.name!r} is not a species of phase {self.phase.name!r}"
            raise ValueError(msg)
        if self.species in self.phase.reduced:
            msg = (
                f"{self.species.name!r} shares the occupancy of phase "
                f"{self.phase.name!r}: it is not what the layer is made of"
            )
            raise ValueError(msg)

    def thickness_rate(self, production):
        """dL/dt [m.s-1] of a layer on whose outer face the species is made at
        the rate ``production`` [mol.m-2.s-1], per unit area of that face."""
        return self.molar_volume * production

    def density(self, shell: Shell):
        """Moles of lithium bound in the layers per unit volume of electrode
        [mol.m-3]."""
        return self.lithium_content * shell.volume_fraction / self.molar_volume

    def amount(self, shell: Shell):
        """Moles of lithium bound in the layers of an electrode, per unit
        cross-section [mol.m-2]."""
        macro = shell.domain.parent
        if macro is None or macro.scale is not Scale.MACRO:
            msg = (
                f"Shell {shell.domain.name!r} has no macroscale domain to "
                "integrate over; use density"
            )
            raise ValueError(msg)
        return pybamm.Integral(self.density(shell), macro.spatial_variable)


class Conservation:
    """The balances of a model, stored per phase and domain."""

    def __init__(self):
        self._balances: dict[tuple[str, str], Balance] = {}
        self._charge_balances: dict[tuple[str, str], ChargeBalance] = {}
        self._deposits: dict[tuple[str, str], tuple[Deposit, Shell]] = {}

    def add_deposit(self, deposit: Deposit, shell: Shell) -> Deposit:
        """Store what the layers of ``shell`` are made of, so that the lithium
        bound in them is counted by :meth:`total`."""
        key = (deposit.phase.name, shell.domain.name)
        if key in self._deposits:
            msg = f"Phase {key[0]!r} already has a deposit in {key[1]!r}"
            raise ValueError(msg)
        self._deposits[key] = (deposit, shell)
        return deposit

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
        """The generated algebraic equations, ready for ``model.algebraic``:
        the charge balances, and the laws of the potentials that drive a
        mass balance."""
        equations = {
            b.potential: b.algebraic for b in self if isinstance(b, PotentialBalance)
        }
        for balance in self._charge_balances.values():
            equations[balance.potential] = balance.algebraic
        return equations

    @property
    def boundary_conditions(self) -> dict[pybamm.Symbol, dict]:
        """The boundary conditions, ready for ``model.boundary_conditions``."""
        conditions = {b.occupancy: b.boundary_conditions for b in self}
        for balance in self:
            if isinstance(balance, PotentialBalance):
                conditions[balance.potential] = balance.potential_boundary_conditions
        for balance in self._charge_balances.values():
            conditions[balance.potential] = balance.boundary_conditions
        return conditions

    def total(self, *phases: Phase) -> pybamm.Symbol:
        """Moles of lithium in the given phases over all their domains, per
        unit cross-section [mol.m-2]: the mobile species and what is bound in
        their deposits. A conservation diagnostic."""
        names = {phase.name for phase in phases}
        amounts = [b.amount for b in self if b.phase.name in names]
        amounts += [
            deposit.amount(shell)
            for deposit, shell in self._deposits.values()
            if deposit.phase.name in names
        ]
        if not amounts:
            msg = f"No balance has been declared for {sorted(names)}"
            raise KeyError(msg)
        total = amounts[0]
        for amount in amounts[1:]:
            total = total + amount
        return total
