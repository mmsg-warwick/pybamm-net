"""The full cell: SEI 2, (G1)-(G11), without the SEI or with a growing one on
the negative particles."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import pybamm

from ..constitutive import (
    GradientEnergy,
    LatticeDiffusion,
    LatticeGas,
    LatticeMobility,
    MeasuredDiffusion,
    MeasuredTwoCarrierTransport,
    MixingFunction,
    OCPMixingFunction,
    RedlichKister,
    SolvationMixture,
    TwoCarrierTransport,
    bound_events,
    bruggeman,
    closure_event,
    flat_boundary_value,
    from_ocp,
    occupancy,
)
from ..constitutive.effective import Rule
from ..constitutive.thermodynamics import F, R
from ..constitutive.variables import BOUND_MARGIN
from ..geometry import Domain, Shell, sphere_specific_area
from ..reactions import (
    butler_volmer,
    cathodic_gate,
    gibbs_energy_from_ocp,
    log_activities,
    overpotential,
)
from ..reactions.sei2 import (
    ELECTRON_TRANSFER,
    FORMATION,
    INTERCALATION,
    ION_TRANSFER,
    SEI_INTERCALATION,
)
from ..species import (
    Balance,
    ChargeBalance,
    Conservation,
    Deposit,
    Exchange,
    PotentialBalance,
)
from ..species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE, SEI, SEI_PRODUCT

KINETICS = ("arcsinh", "explicit")
PROPERTIES = ("specific", "measured")
COMPONENTS = ("negative", "positive", "electrolyte")
ELECTRODES = ("negative", "positive")


@dataclass(frozen=True)
class _Electrode:
    """What the cell needs to know about an electrode once it is built."""

    domain: Domain
    particle: Domain
    y_s: pybamm.Symbol
    phi_s: pybamm.Symbol
    phi_e: pybamm.Symbol
    j: pybamm.Symbol
    specific_area: Any
    c_max: Any
    U: pybamm.Symbol
    eta: pybamm.Symbol
    #: What the electrolyte exchanges with the electrode, per unit area
    #: ``area_e`` of the interface it has with it: the lithium ions [mol.m-2.s-1]
    #: and the current [A.m-2] that leave it
    flux_e: pybamm.Symbol
    current_e: pybamm.Symbol
    area_e: Any
    porosity: Any
    porosity_rate: Any = None


class FullCell(pybamm.lithium_ion.BaseModel):
    """Homogenised non-equilibrium-thermodynamics model of a full cell:
    negative electrode, separator and positive electrode, with one
    intercalation reaction in each electrode and, optionally, an SEI on the
    negative particles.

    The unknowns are the occupancies of the particles and of the electrolyte,
    the potentials of the two solids and of the electrolyte and, with arcsinh
    kinetics, the interfacial current densities. The electrolyte potential is
    the electrostatic one, not the potential against a lithium reference of
    PyBaMM's models. Current densities are anodic-positive, and a positive
    applied current discharges the cell.

    The model can be driven by a current or by a ``pybamm.Experiment`` with
    current, voltage, power and rest steps.

    Parameters
    ----------
    properties
        "specific" or "measured", for the whole cell or under "negative",
        "positive" and "electrolyte" ("specific" where not given).

        Specific properties are those of the theory: reference diffusivities
        and a charge mobility, with the mixing functions giving the rest, and a
        reaction Gibbs energy for each electrode.

        Measured properties are the functions tabulated for a cell, under the
        names of PyBaMM's parameter sets. For the electrolyte: "Electrolyte
        conductivity [S.m-1]" and "Electrolyte diffusivity [m2.s-1]" as
        functions of concentration and temperature, the diffusivity with the
        thermodynamic factor inside. For an electrode: "... particle
        diffusivity [m2.s-1]" as a function of stoichiometry and temperature,
        and "... electrode OCP [V]" as a function of stoichiometry, from which
        come its mixing function and its reaction Gibbs energy.
    mixing
        Mixing functions under "negative", "positive" and "electrolyte". Those
        not given are the defaults: the solvation mixture for the electrolyte;
        for an electrode, Redlich-Kister with 13 (negative) or 9 (positive)
        terms with specific properties, as in the default parameter set, and
        the one of its open-circuit potential with measured properties. For any
        electrode whose mixing function comes from :func:`from_ocp`, the
        reaction Gibbs energy is taken from the open-circuit potential, which
        holds against lithium in an electrolyte at "Reference electrolyte
        concentration for OCP [mol.m-3]".
    electrolyte_efficiency
        Effective-property rules of the electrolyte under "negative electrode",
        "separator" and "positive electrode"; Bruggeman by default.
    solid_efficiency
        Effective-property rules of the solid conductivity under "negative
        electrode" and "positive electrode"; Bruggeman by default.
    sei
        Whether the negative particles carry an SEI: a layer of a mixed
        conductor of lithium ions and electrons that grows into the pore. The
        layer is resolved across its thickness at every point of the electrode:
        the occupancy of its lithium ions and its potential are fields on it.
        Lithium crosses it by intercalation at its inner face and ion transfer
        at its outer face; electrons enter it at the inner face, at
        equilibrium; and formation, at the outer face, takes lithium ions and
        solvent from the electrolyte and electrons from the layer to make more
        of it. Formation runs one way. The reactions of the layer follow
        Butler-Volmer explicitly, whatever ``kinetics`` is, with constant
        exchange-current densities for ion transfer and formation. Its mixing
        function, under "SEI" in ``mixing``, is the ideal lattice by default.
    phase_separating
        The electrodes, "negative" or "positive" or both, whose active material
        changes phase, as LiFePO4 does. Its free energy then has a gradient
        term (Cahn and Hilliard): the chemical potential of the intercalated
        lithium, in units of R T, is

            mu = f(y) - l^2 div(grad y),

        an unknown field in each particle next to the stoichiometry, with l
        the "... particle gradient length [m]". The flux in the particle is
        -c_max D0 y (1 - y) grad mu, with D0 the "... particle reference
        diffusivity [m2.s-1]", the stoichiometry has no gradient at the surface,
        and the intercalation reaction takes mu at the surface where it would
        take f at the surface stoichiometry. The mixing function is by default
        the lattice gas with the "... electrode interaction parameter [-]",
        which separates into two phases below -2. The electrode needs specific
        properties, and the mesh of its particles has to resolve the interface
        between the phases, about l wide.
    kinetics
        "arcsinh": the interfacial current density is an algebraic unknown and
        Butler-Volmer is imposed as eta = (2RT/F) arcsinh(j / 2 j0), which
        needs ``alpha`` = 1/2. "explicit": j is the Butler-Volmer expression.
    alpha
        Charge-transfer coefficient.
    bound_margin
        Distance from the ends of the domain of each mixing function at which
        the simulation stops.
    name
        Name of the model.
    """

    def __init__(
        self,
        properties: str | Mapping[str, str] = "specific",
        mixing: Mapping[str, MixingFunction] | None = None,
        electrolyte_efficiency: Mapping[str, Rule] | None = None,
        solid_efficiency: Mapping[str, Rule] | None = None,
        kinetics: str = "arcsinh",
        alpha: float = 0.5,
        bound_margin: float = BOUND_MARGIN,
        name: str | None = None,
        sei: bool = False,
        phase_separating: str | Collection[str] = (),
    ):
        if name is None:
            name = "Full cell with SEI" if sei else "SEI-free full cell"
        self.sei = sei
        # The lithium-ion base model is what lets pybamm.Experiment drive the cell
        super().__init__(name=name)
        # PyBaMM's electrode state-of-health solver reads open-circuit potential
        # functions under the DFN names, which this model does not have
        self.calc_esoh = False
        if kinetics not in KINETICS:
            msg = f"kinetics must be one of {KINETICS}, got {kinetics!r}"
            raise ValueError(msg)
        if kinetics == "arcsinh" and alpha != 0.5:
            msg = "arcsinh kinetics need alpha = 0.5; use kinetics='explicit'"
            raise ValueError(msg)
        self.kinetics = kinetics
        self.alpha = alpha
        self.bound_margin = bound_margin
        if isinstance(properties, str):
            properties = dict.fromkeys(COMPONENTS, properties)
        self.properties = dict.fromkeys(COMPONENTS, "specific") | dict(properties)
        for component, kind in self.properties.items():
            if component not in COMPONENTS or kind not in PROPERTIES:
                msg = (
                    f"properties must be one of {PROPERTIES} for each of "
                    f"{COMPONENTS}, got {component!r}: {kind!r}"
                )
                raise ValueError(msg)
        if isinstance(phase_separating, str):
            phase_separating = (phase_separating,)
        self.phase_separating = tuple(phase_separating)
        for electrode in self.phase_separating:
            if electrode not in ELECTRODES:
                msg = f"phase_separating must be among {ELECTRODES}, got {electrode!r}"
                raise ValueError(msg)
            if self.properties[electrode] != "specific":
                msg = (
                    f"A phase-separating {electrode} electrode needs specific "
                    "properties: a measured diffusivity has the thermodynamic "
                    "factor inside, which is negative where the phases separate"
                )
                raise ValueError(msg)
            if sei and electrode == "negative":
                msg = "A phase-separating negative electrode cannot carry an SEI"
                raise ValueError(msg)
        self.T = pybamm.Parameter("Reference temperature [K]")
        terms = {"negative": 13, "positive": 9}
        self.mixing = {
            **{
                name: (
                    from_ocp(self._ocp(name), self.T)
                    if self.properties[name] == "measured"
                    else LatticeGas(
                        pybamm.Parameter(
                            f"{name.capitalize()} electrode interaction parameter [-]"
                        )
                    )
                    if name in self.phase_separating
                    else RedlichKister.from_parameters(name.capitalize(), n)
                )
                for name, n in terms.items()
            },
            "electrolyte": SolvationMixture(
                pybamm.Parameter("Electrolyte solvation number [-]")
            ),
            "SEI": LatticeGas(),
            **(mixing or {}),
        }
        self._electrolyte_efficiency = {
            f"{name} electrode" if name != "separator" else name: bruggeman(
                pybamm.Parameter(
                    f"{name.capitalize()}"
                    f"{'' if name == 'separator' else ' electrode'}"
                    " Bruggeman coefficient (electrolyte)"
                )
            )
            for name in ("negative", "separator", "positive")
        } | dict(electrolyte_efficiency or {})
        self._solid_efficiency = {
            f"{name} electrode": bruggeman(
                pybamm.Parameter(
                    f"{name.capitalize()} electrode Bruggeman coefficient (electrode)"
                )
            )
            for name in ("negative", "positive")
        } | dict(solid_efficiency or {})

        self.conservation = Conservation()

        # Domains: the electrolyte lives on the three of them taken as one
        self.negative = Domain("negative electrode", "x_n")
        self.separator = Domain("separator", "x_s")
        self.positive = Domain("positive electrode", "x_p")
        self.cell = Domain.union(
            "cell", "x", self.negative, self.separator, self.positive
        )

        # Applied current density [A.m-2], positive on discharge
        current = pybamm.FunctionParameter(
            "Current function [A]", {"Time [s]": pybamm.t}
        )
        self.area = (
            pybamm.Parameter("Electrode width [m]")
            * pybamm.Parameter("Electrode height [m]")
            * pybamm.Parameter(
                "Number of electrodes connected in parallel to make a cell"
            )
        )
        i_app = current / self.area

        # Electrolyte unknowns
        mixing_e = self.mixing["electrolyte"]
        y_e = occupancy("electrolyte occupancy", mixing_e, self.cell)
        phi_e = self.cell.variable("electrolyte electrostatic potential [V]")
        c_tot = pybamm.Parameter("Maximum electrolyte concentration [mol.m-3]")
        y_e_init = (
            pybamm.Parameter("Initial concentration in electrolyte [mol.m-3]") / c_tot
        )
        # Composition of the electrolyte in which potentials against lithium,
        # the open-circuit potentials among them, are measured
        self.f_e_ref = mixing_e.f(
            pybamm.Parameter("Reference electrolyte concentration for OCP [mol.m-3]")
            / c_tot
        )

        # Electrodes. The initial potentials come from walking the equilibrium
        # chain: solid (0 V) -> electrolyte -> positive solid.
        y_e_n, _, y_e_p = y_e.children
        phi_e_n, _, phi_e_p = phi_e.children
        if sei:
            # through the layer: electrons into it, then ions out of it
            y_sei_init = pybamm.Parameter("Initial SEI occupancy [-]")
            potentials = self._sei_potentials(
                "negative",
                self._initial_stoichiometry("negative"),
                y_sei_init,
                y_sei_init,
                y_e_init,
            )
            phi_sei_init = ELECTRON_TRANSFER.potential_across(
                ACTIVE_MATERIAL, 0.0, potentials[ELECTRON_TRANSFER.name]
            )
            phi_e_init = ION_TRANSFER.potential_across(
                SEI, phi_sei_init, potentials[ION_TRANSFER.name]
            )
        else:
            U_n_init = self._equilibrium_potential("negative", y_e_init)
            phi_e_init = INTERCALATION.potential_across(ACTIVE_MATERIAL, 0.0, U_n_init)
        U_p_init = self._equilibrium_potential("positive", y_e_init)
        phi_s_p_init = INTERCALATION.potential_across(ELECTROLYTE, phi_e_init, U_p_init)
        negative = (self._electrode_with_sei if sei else self._electrode)(
            "negative",
            self.negative,
            y_e_n,
            phi_e_n,
            phi_s_init=pybamm.Scalar(0),
            # earthed at the current collector, insulated at the separator
            boundary_potentials={"left": pybamm.Scalar(0)},
            **({"y_sei_init": y_sei_init, "phi_sei_init": phi_sei_init} if sei else {}),
        )
        positive = self._electrode(
            "positive",
            self.positive,
            y_e_p,
            phi_e_p,
            phi_s_init=phi_s_p_init,
            # the applied current leaves through the current collector
            boundary_currents={"right": i_app},
        )

        # Electrolyte: lithium ions and current enter it from the particles
        porosities = (
            negative.porosity,
            pybamm.Parameter("Separator porosity"),
            positive.porosity,
        )
        eps_e = self.cell.piecewise(*porosities)
        efficiency = self.cell.piecewise(
            *(
                self._electrolyte_efficiency[d.name](porosity)
                for d, porosity in zip(self._macro, porosities, strict=True)
            )
        )
        # a layer that grows takes the pore from the electrolyte
        eps_e_rate = None
        if negative.porosity_rate is not None:
            eps_e_rate = self.cell.piecewise(negative.porosity_rate, 0, 0)
        t_plus = pybamm.Parameter("Cation transference number")
        if self.properties["electrolyte"] == "measured":

            def measured(name):
                return lambda c: pybamm.FunctionParameter(
                    name,
                    {
                        "Electrolyte concentration [mol.m-3]": c,
                        "Temperature [K]": self.T,
                    },
                )

            closure = MeasuredTwoCarrierTransport(
                mixing_e,
                c_tot,
                conductivity_function=measured("Electrolyte conductivity [S.m-1]"),
                diffusivity_function=measured("Electrolyte diffusivity [m2.s-1]"),
                t_plus=t_plus,
                T=self.T,
            )
        else:
            closure = TwoCarrierTransport(
                mixing_e,
                c_tot,
                D=pybamm.Parameter("Electrolyte reference diffusivity [m2.s-1]"),
                lambda_=pybamm.Parameter(
                    "Charge mobility in the electrolyte [m2.V-1.s-1]"
                ),
                t_plus=t_plus,
                T=self.T,
            )
        j = self.cell.piecewise(negative.j, 0, positive.j)
        area = self.cell.piecewise(negative.area_e, 0, positive.area_e)
        flux = self.cell.piecewise(negative.flux_e, 0, positive.flux_e)
        current_out = self.cell.piecewise(negative.current_e, 0, positive.current_e)
        i_e = closure.current(y_e, phi_e, efficiency)
        self.conservation.add(
            Balance(
                ELECTROLYTE,
                self.cell,
                y_e,
                closure.gradient_coefficient(y_e, efficiency),
                site_concentration=c_tot,
                volume_fraction=eps_e,
                volume_fraction_rate=eps_e_rate,
                exchanges=[Exchange(flux, area)],
                drift=closure.drift(i_e),
            )
        )
        self.conservation.add_charge(
            ChargeBalance(
                ELECTROLYTE,
                self.cell,
                phi_e,
                closure.conductivity(y_e, efficiency),
                exchanges=[Exchange(current_out, area)],
                drift=closure.diffusion_current(y_e, efficiency),
            )
        )

        # Discharge capacity
        Q = pybamm.Variable("Discharge capacity [A.h]")

        self.rhs.update({**self.conservation.rhs, Q: current / 3600})
        self.algebraic.update(self.conservation.algebraic)
        self.boundary_conditions = self.conservation.boundary_conditions
        self.initial_conditions.update(
            {y_e: y_e_init, phi_e: phi_e_init, Q: pybamm.Scalar(0)}
        )

        voltage = pybamm.boundary_value(
            positive.phi_s, "right"
        ) - pybamm.boundary_value(negative.phi_s, "left")
        self.events += [
            *bound_events("electrolyte occupancy", y_e, mixing_e, bound_margin),
            pybamm.Event(
                "Minimum voltage [V]",
                voltage - pybamm.Parameter("Lower voltage cut-off [V]"),
            ),
            pybamm.Event(
                "Maximum voltage [V]",
                pybamm.Parameter("Upper voltage cut-off [V]") - voltage,
            ),
        ]

        # Potentials against a lithium reference in the electrolyte, as measured
        # and as in PyBaMM's models
        def shift(y):
            return R * self.T / F * (mixing_e.f(y) - self.f_e_ref)

        phi_e_li = phi_e + shift(y_e)
        for electrode, y in ((negative, y_e_n), (positive, y_e_p)):
            Name = electrode.domain.name.capitalize()
            difference = electrode.phi_s - electrode.phi_e - shift(y)
            self.variables.update(
                {
                    f"{Name} surface potential difference [V]": difference,
                    f"{Name} open-circuit potential [V]": electrode.U - shift(y),
                }
            )

        lithium_s = self.conservation.total(ACTIVE_MATERIAL) * self.area
        lithium_e = self.conservation.total(ELECTROLYTE) * self.area
        lithium = lithium_s + lithium_e
        if sei:
            lithium_sei = self.conservation.total(SEI) * self.area
            lithium = lithium + lithium_sei
            self.variables.update(
                {
                    "Total lithium in SEI [mol]": lithium_sei,
                    "Electrolyte volume fraction": eps_e,
                }
            )
        self.variables.update(
            {
                "Time [s]": pybamm.t,
                "Time [h]": pybamm.t / 3600,
                **self._circuit_variables(current, i_app, voltage),
                "Discharge capacity [A.h]": Q,
                "x [m]": self.cell.spatial_variable,
                y_e.name: y_e,
                "Electrolyte concentration [mol.m-3]": c_tot * y_e,
                phi_e.name: phi_e,
                "Electrolyte potential [V]": phi_e_li,
                "Electrolyte current density [A.m-2]": i_e,
                "Interfacial current density [A.m-2]": j,
                "Total lithium in particles [mol]": lithium_s,
                "Total lithium in electrolyte [mol]": lithium_e,
                "Total lithium [mol]": lithium,
            }
        )

    @staticmethod
    def _circuit_variables(current, i_app, voltage) -> dict:
        """The cell-level variables that experiments read: their controls,
        their terminations and their summaries."""
        capacity = pybamm.Parameter("Nominal cell capacity [A.h]")
        cells = pybamm.Parameter(
            "Number of cells connected in series to make a battery"
        )
        return {
            "Current [A]": current,
            "Current variable [A]": current,
            "Current density [A.m-2]": i_app,
            "C-rate": current / capacity,
            "Voltage [V]": voltage,
            "Voltage expression [V]": voltage,
            "Battery voltage [V]": voltage * cells,
            "Power [W]": voltage * current,
            "Resistance [Ohm]": voltage / current,
        }

    @property
    def _macro(self) -> tuple[Domain, Domain, Domain]:
        return self.cell.subdomains

    def _equilibrium_potential(self, name: str, y_e, y_s=None, mu_s=None):
        """Equilibrium potential of the intercalation reaction of an electrode
        [V]; at its initial stoichiometry unless ``y_s`` is given, and with the
        chemical potential ``mu_s`` of its lithium, in units of R T, where
        that is not the mixing function at ``y_s``."""
        if y_s is None:
            y_s = self._initial_stoichiometry(name)
        f = {
            ACTIVE_MATERIAL.name: log_activities(
                ACTIVE_MATERIAL, self.mixing[name], y_s, chemical_potential=mu_s
            ),
            ELECTROLYTE.name: self.mixing["electrolyte"].f(y_e),
        }
        return INTERCALATION.equilibrium_potential(self._gibbs_energy(name), f, self.T)

    @staticmethod
    def _initial_stoichiometry(name: str):
        return pybamm.Parameter(
            f"Initial concentration in {name} electrode [mol.m-3]"
        ) / pybamm.Parameter(f"Maximum concentration in {name} electrode [mol.m-3]")

    def _gibbs_energy(self, name: str):
        """Gibbs energy of the intercalation reaction of an electrode, in units
        of R T."""
        mixing = self.mixing[name]
        if isinstance(mixing, OCPMixingFunction):
            return gibbs_energy_from_ocp(mixing.U_ref, self.f_e_ref, self.T)
        return pybamm.Parameter(
            f"{name.capitalize()} electrode dimensionless reaction Gibbs energy [-]"
        )

    def _sei_potentials(self, name: str, y_surf, y_inner, y_outer, y_e) -> dict:
        """Equilibrium potentials [V] of the four reactions of a particle with
        an SEI, under their names, for the occupancies at the two faces of the
        layer.

        Intercalation through the layer is intercalation at its inner face
        after ion transfer at its outer face, so the Gibbs energies of the two
        add up to that of the electrode without the layer.
        """
        delta_g_ion = pybamm.Parameter(
            "SEI ion-transfer dimensionless reaction Gibbs energy [-]"
        )
        delta_g = {
            SEI_INTERCALATION: self._gibbs_energy(name) - delta_g_ion,
            ELECTRON_TRANSFER: pybamm.Parameter(
                "SEI electron-transfer dimensionless reaction Gibbs energy [-]"
            ),
            ION_TRANSFER: delta_g_ion,
            FORMATION: pybamm.Parameter(
                "SEI formation dimensionless reaction Gibbs energy [-]"
            ),
        }
        particle = log_activities(ACTIVE_MATERIAL, self.mixing[name], y_surf)
        electrolyte = log_activities(ELECTROLYTE, self.mixing["electrolyte"], y_e)
        potentials = {}
        for reaction, energy in delta_g.items():
            inner = reaction in (SEI_INTERCALATION, ELECTRON_TRANSFER)
            f = {
                ACTIVE_MATERIAL.name: particle,
                ELECTROLYTE.name: electrolyte,
                SEI.name: log_activities(
                    SEI, self.mixing["SEI"], y_inner if inner else y_outer
                ),
            }
            potentials[reaction.name] = reaction.equilibrium_potential(
                energy, f, self.T
            )
        return potentials

    @staticmethod
    def _ocp(name: str):
        """Measured open-circuit potential of an electrode [V] as a function of
        stoichiometry."""
        Name = name.capitalize()
        return lambda y: pybamm.FunctionParameter(
            f"{Name} electrode OCP [V]", {f"{Name} particle stoichiometry": y}
        )

    def _electrode(
        self, name: str, domain: Domain, y_e, phi_e, phi_s_init, **boundaries
    ) -> _Electrode:
        """Add the particles, the solid potential and the kinetics of an
        electrode; the electrolyte in it is given."""
        Name = name.capitalize()
        mixing = self.mixing[name]
        particle = Domain.particle(f"{name} particle", f"r_{name[0]}", parent=domain)
        c_max = pybamm.Parameter(f"Maximum concentration in {name} electrode [mol.m-3]")
        eps_s = pybamm.Parameter(f"{Name} electrode active material volume fraction")
        radius = pybamm.Parameter(f"{Name} particle radius [m]")
        specific_area = sphere_specific_area(eps_s, radius)

        y_s = occupancy(f"{Name} particle stoichiometry", mixing, particle)
        phi_s = domain.variable(f"{Name} electrode potential [V]")
        y_surf = pybamm.surf(y_s)
        separates = name in self.phase_separating
        mu_s = mu_surf = None
        if separates:
            # the stoichiometry has no gradient at the surface
            y_surf = flat_boundary_value(y_s)
            # the chemical potential of the lithium is a field of its own, and
            # the reaction sees its value at the surface
            mu_s = particle.variable(
                f"{Name} particle dimensionless chemical potential [-]"
            )
            mu_surf = pybamm.surf(mu_s)

        # Kinetics
        U = self._equilibrium_potential(name, y_e, y_surf, mu_surf)
        phi = {ACTIVE_MATERIAL.name: phi_s, ELECTROLYTE.name: phi_e}
        eta = INTERCALATION.overpotential(phi, U)
        j0 = pybamm.FunctionParameter(
            f"{Name} electrode exchange-current density [A.m-2]",
            {
                "Electrolyte concentration [mol.m-3]": y_e
                * pybamm.Parameter("Maximum electrolyte concentration [mol.m-3]"),
                f"{Name} particle surface concentration [mol.m-3]": c_max * y_surf,
                f"Maximum concentration in {name} electrode [mol.m-3]": c_max,
                "Temperature [K]": self.T,
            },
        )
        if self.kinetics == "arcsinh":
            j = domain.variable(f"{Name} electrode interfacial current density [A.m-2]")
            self.algebraic[j] = eta - overpotential(j, j0, self.T)
            self.initial_conditions[j] = pybamm.Scalar(0)
        else:
            j = butler_volmer(j0, eta, self.T, self.alpha)

        # Lithium in the particles
        exchanges = [Exchange(INTERCALATION.outward_flux(ACTIVE_MATERIAL, j))]
        y_s_init = self._initial_stoichiometry(name)
        if separates:
            energy = GradientEnergy(
                mixing, pybamm.Parameter(f"{Name} particle gradient length [m]")
            )
            diffusion = LatticeMobility(
                c_max,
                pybamm.Parameter(f"{Name} particle reference diffusivity [m2.s-1]"),
            )
            self.conservation.add(
                PotentialBalance(
                    ACTIVE_MATERIAL,
                    particle,
                    y_s,
                    diffusion.mobility(y_s),
                    site_concentration=c_max,
                    volume_fraction=eps_s,
                    exchanges=exchanges,
                    potential=mu_s,
                    potential_law=energy.chemical_potential(y_s),
                )
            )
            # uniform particles: no gradient, so the potential is f
            self.initial_conditions[mu_s] = mixing.f(y_s_init)
        else:
            if self.properties[name] == "measured":
                diffusion = MeasuredDiffusion(
                    c_max,
                    lambda y: pybamm.FunctionParameter(
                        f"{Name} particle diffusivity [m2.s-1]",
                        {
                            f"{Name} particle stoichiometry": y,
                            "Temperature [K]": self.T,
                        },
                    ),
                )
            else:
                diffusion = LatticeDiffusion(
                    mixing,
                    c_max,
                    pybamm.Parameter(f"{Name} particle reference diffusivity [m2.s-1]"),
                )
            self.conservation.add(
                Balance(
                    ACTIVE_MATERIAL,
                    particle,
                    y_s,
                    diffusion.gradient_coefficient(y_s),
                    site_concentration=c_max,
                    volume_fraction=eps_s,
                    exchanges=exchanges,
                )
            )
        self.initial_conditions[y_s] = y_s_init

        # Charge in the solid
        conductivity = pybamm.Parameter(
            f"{Name} electrode conductivity [S.m-1]"
        ) * self._solid_efficiency[domain.name](eps_s)
        balance = self.conservation.add_charge(
            ChargeBalance(
                ACTIVE_MATERIAL,
                domain,
                phi_s,
                conductivity,
                exchanges=[
                    Exchange(
                        INTERCALATION.outward_current(ACTIVE_MATERIAL, j),
                        specific_area,
                    )
                ],
                **boundaries,
            )
        )
        self.initial_conditions[phi_s] = phi_s_init

        # The mixing function is evaluated at the surface, which is extrapolated
        # and can leave the domain before any value inside the particle does.
        margin = self.bound_margin
        self.events += [
            *bound_events(f"{name} particle stoichiometry", y_s, mixing, margin),
            *bound_events(
                f"{name} particle surface stoichiometry", y_surf, mixing, margin
            ),
        ]
        self.variables.update(
            {
                f"x_{name[0]} [m]": domain.spatial_variable,
                f"r_{name[0]} [m]": particle.spatial_variable,
                y_s.name: y_s,
                f"{Name} particle concentration [mol.m-3]": c_max * y_s,
                f"{Name} particle surface stoichiometry": y_surf,
                f"{Name} particle surface concentration [mol.m-3]": c_max * y_surf,
                phi_s.name: phi_s,
                f"{Name} electrode current density [A.m-2]": balance.current,
                f"{Name} electrode interfacial current density [A.m-2]": j,
                f"{Name} electrode equilibrium potential [V]": U,
                f"{Name} electrode reaction overpotential [V]": eta,
            }
        )
        if separates:
            self.variables.update(
                {
                    mu_s.name: mu_s,
                    f"{Name} particle surface dimensionless chemical potential [-]": (
                        mu_surf
                    ),
                }
            )
        return _Electrode(
            domain,
            particle,
            y_s,
            phi_s,
            phi_e,
            j,
            specific_area,
            c_max,
            U,
            eta,
            flux_e=INTERCALATION.outward_flux(ELECTROLYTE, j),
            current_e=INTERCALATION.outward_current(ELECTROLYTE, j),
            area_e=specific_area,
            porosity=pybamm.Parameter(f"{domain.name.capitalize()} porosity"),
        )

    def _electrode_with_sei(
        self,
        name: str,
        domain: Domain,
        y_e,
        phi_e,
        phi_s_init,
        y_sei_init,
        phi_sei_init,
        **boundaries,
    ) -> _Electrode:
        """Add an electrode whose particles carry an SEI: the particles, the
        layer on them, the solid potential and the four reactions."""
        Name = name.capitalize()
        T = self.T
        mixing, mixing_sei = self.mixing[name], self.mixing["SEI"]
        particle = Domain.particle(f"{name} particle", f"r_{name[0]}", parent=domain)
        self.sei_domain = Shell.coordinate_domain(
            f"{name} particle SEI", f"xi_{name[0]}", parent=domain
        )
        c_max = pybamm.Parameter(f"Maximum concentration in {name} electrode [mol.m-3]")
        eps_s = pybamm.Parameter(f"{Name} electrode active material volume fraction")
        radius = pybamm.Parameter(f"{Name} particle radius [m]")
        specific_area = sphere_specific_area(eps_s, radius)
        c_sei = pybamm.Parameter("Maximum SEI concentration [mol.m-3]")
        thickness_init = pybamm.Parameter("Initial SEI thickness [m]")

        y_s = occupancy(f"{Name} particle stoichiometry", mixing, particle)
        phi_s = domain.variable(f"{Name} electrode potential [V]")
        y_sei = occupancy("SEI occupancy", mixing_sei, self.sei_domain)
        # The potential of the layer is solved for with its diffusion potential
        # added: the current is then -sigma times the gradient of the unknown
        psi_sei = self.sei_domain.variable("SEI reduced potential [V]")
        # nanometres: without a scale the tolerances of the solver would not see it
        thickness = domain.variable("SEI thickness [m]", scale=thickness_init)
        y_surf = pybamm.surf(y_s)
        y_inner = pybamm.BoundaryValue(y_sei, "left")
        y_outer = pybamm.BoundaryValue(y_sei, "right")

        # Reactions. Electron transfer is at equilibrium, which gives the
        # potential of the layer at its inner face; the other three have rates.
        U = self._sei_potentials(name, y_surf, y_inner, y_outer, y_e)
        phi_sei_inner = ELECTRON_TRANSFER.potential_across(
            ACTIVE_MATERIAL, phi_s, U[ELECTRON_TRANSFER.name]
        )
        closure = TwoCarrierTransport(
            mixing_sei,
            c_sei,
            D=pybamm.Parameter("SEI reference diffusivity [m2.s-1]"),
            lambda_=pybamm.Parameter("Charge mobility in the SEI [m2.V-1.s-1]"),
            t_plus=pybamm.Parameter("SEI cation transference number"),
            T=T,
        )
        phi_sei = psi_sei - closure.diffusion_potential(y_sei)
        phi_sei_outer = pybamm.BoundaryValue(
            psi_sei, "right"
        ) - closure.diffusion_potential(y_outer)
        eta_int = SEI_INTERCALATION.overpotential(
            {ACTIVE_MATERIAL.name: phi_s, SEI.name: phi_sei_inner},
            U[SEI_INTERCALATION.name],
        )
        outer = {SEI.name: phi_sei_outer, ELECTROLYTE.name: phi_e}
        eta_ion = ION_TRANSFER.overpotential(outer, U[ION_TRANSFER.name])
        eta_form = FORMATION.overpotential(outer, U[FORMATION.name])
        j0_int = pybamm.FunctionParameter(
            f"{Name} electrode exchange-current density [A.m-2]",
            {
                # the electrolyte beyond the layer: sets written for a cell
                # without one take it
                "Electrolyte concentration [mol.m-3]": y_e
                * pybamm.Parameter("Maximum electrolyte concentration [mol.m-3]"),
                f"{Name} particle surface concentration [mol.m-3]": c_max * y_surf,
                f"Maximum concentration in {name} electrode [mol.m-3]": c_max,
                "Temperature [K]": T,
            },
        )
        j0_ion = pybamm.Parameter("SEI ion-transfer exchange-current density [A.m-2]")
        j0_form = pybamm.Parameter("SEI formation exchange-current density [A.m-2]")
        j_int = butler_volmer(j0_int, eta_int, T, self.alpha)
        j_ion = butler_volmer(j0_ion, eta_ion, T, self.alpha)
        # one way: the layer can stop growing but does not dissolve
        j_form = butler_volmer(j0_form, eta_form, T, self.alpha) * cathodic_gate(
            eta_form, T
        )
        j_outer = j_ion + j_form  # current through the outer face

        # The layer: formation makes its product on the outer face
        deposit = Deposit(
            SEI, SEI_PRODUCT, pybamm.Parameter("SEI molar volume [m3.mol-1]")
        )
        shell = Shell(
            self.sei_domain,
            radius,
            thickness,
            thickness_rate=deposit.thickness_rate(
                FORMATION.production(SEI_PRODUCT, SEI, j_form)
            ),
            specific_area=specific_area,
        )
        self.shell = shell
        charge = self.conservation.add_charge(
            ChargeBalance(
                SEI,
                shell,
                psi_sei,
                closure.conductivity(y_sei),
                exchanges=[
                    Exchange(ION_TRANSFER.outward_current(SEI, j_ion), side="right"),
                    Exchange(FORMATION.outward_current(SEI, j_form), side="right"),
                ],
                boundary_potentials={
                    "left": phi_sei_inner + closure.diffusion_potential(y_inner)
                },
                resistive=True,
            )
        )
        # The layer stores no charge, so what leaves its outer face entered
        # through its inner one
        j_inner = shell.outer_area_ratio * j_outer
        mass = self.conservation.add(
            Balance(
                SEI,
                shell,
                y_sei,
                closure.gradient_coefficient(y_sei),
                site_concentration=c_sei,
                exchanges=[
                    Exchange(SEI_INTERCALATION.outward_flux(SEI, j_int), side="left"),
                    Exchange(ION_TRANSFER.outward_flux(SEI, j_ion), side="right"),
                ],
                # Migration, t i / F, carries nearly all of the flux. The layer
                # stores no charge, so it has no divergence and enters through
                # the faces alone; its divergence taken numerically would be
                # the residual of the charge balance, which is zero only to
                # the tolerance of the solver and swamps the diffusion.
                boundary_drifts={
                    "left": -closure.drift(j_inner),
                    "right": closure.drift(j_outer),
                },
            )
        )
        self.conservation.add_deposit(deposit, shell)
        self.rhs[thickness] = shell.thickness_rate
        self.initial_conditions.update(
            {
                thickness: thickness_init,
                y_sei: y_sei_init,
                psi_sei: phi_sei_init + closure.diffusion_potential(y_sei_init),
            }
        )
        porosity = pybamm.Parameter(
            f"{Name} electrode porosity"
        ) - shell.volume_fraction_gained(thickness_init)

        # Lithium in the particles
        if self.properties[name] == "measured":
            diffusion = MeasuredDiffusion(
                c_max,
                lambda y: pybamm.FunctionParameter(
                    f"{Name} particle diffusivity [m2.s-1]",
                    {f"{Name} particle stoichiometry": y, "Temperature [K]": T},
                ),
            )
        else:
            diffusion = LatticeDiffusion(
                mixing,
                c_max,
                pybamm.Parameter(f"{Name} particle reference diffusivity [m2.s-1]"),
            )
        self.conservation.add(
            Balance(
                ACTIVE_MATERIAL,
                particle,
                y_s,
                diffusion.gradient_coefficient(y_s),
                site_concentration=c_max,
                volume_fraction=eps_s,
                exchanges=[
                    Exchange(SEI_INTERCALATION.outward_flux(ACTIVE_MATERIAL, j_int))
                ],
            )
        )
        self.initial_conditions[y_s] = self._initial_stoichiometry(name)

        # Charge in the solid: lithium and electrons leave it for the layer, and
        # together they carry what leaves the layer at its outer face
        conductivity = pybamm.Parameter(
            f"{Name} electrode conductivity [S.m-1]"
        ) * self._solid_efficiency[domain.name](eps_s)
        balance = self.conservation.add_charge(
            ChargeBalance(
                ACTIVE_MATERIAL,
                domain,
                phi_s,
                conductivity,
                exchanges=[Exchange(j_outer, shell.outer_specific_area)],
                **boundaries,
            )
        )
        self.initial_conditions[phi_s] = phi_s_init

        margin = self.bound_margin
        self.events += [
            *bound_events(f"{name} particle stoichiometry", y_s, mixing, margin),
            *bound_events(
                f"{name} particle surface stoichiometry", y_surf, mixing, margin
            ),
            *bound_events("SEI occupancy", y_sei, mixing_sei, margin),
            *bound_events("SEI inner-face occupancy", y_inner, mixing_sei, margin),
            *bound_events("SEI outer-face occupancy", y_outer, mixing_sei, margin),
            closure_event("Pore closure", porosity),
        ]
        U_cell = self._equilibrium_potential(name, y_e, y_surf)
        self.variables.update(
            {
                f"x_{name[0]} [m]": domain.spatial_variable,
                f"r_{name[0]} [m]": particle.spatial_variable,
                f"xi_{name[0]}": shell.xi,
                y_s.name: y_s,
                f"{Name} particle concentration [mol.m-3]": c_max * y_s,
                f"{Name} particle surface stoichiometry": y_surf,
                f"{Name} particle surface concentration [mol.m-3]": c_max * y_surf,
                phi_s.name: phi_s,
                f"{Name} electrode current density [A.m-2]": balance.current,
                f"{Name} electrode interfacial current density [A.m-2]": j_int,
                f"{Name} electrode equilibrium potential [V]": U_cell,
                f"{Name} electrode reaction overpotential [V]": eta_int,
                f"{Name} electrode porosity": porosity,
                # the layer
                y_sei.name: y_sei,
                "SEI concentration [mol.m-3]": c_sei * y_sei,
                "SEI inner-face occupancy": y_inner,
                "SEI outer-face occupancy": y_outer,
                psi_sei.name: psi_sei,
                "SEI potential [V]": phi_sei,
                "SEI potential at inner face [V]": phi_sei_inner,
                "SEI potential at outer face [V]": phi_sei_outer,
                "SEI potential drop [V]": phi_sei_outer - phi_sei_inner,
                "SEI current density [A.m-2]": charge.current,
                thickness.name: thickness,
                "X-averaged SEI thickness [m]": pybamm.x_average(thickness),
                "SEI growth rate [m.s-1]": shell.thickness_rate,
                "SEI outer-face specific area [m-1]": shell.outer_specific_area,
                # its reactions
                "SEI intercalation current density [A.m-2]": j_int,
                "SEI ion-transfer current density [A.m-2]": j_ion,
                "SEI formation current density [A.m-2]": j_form,
                "SEI outer-face current density [A.m-2]": j_outer,
                "SEI electron-transfer current density [A.m-2]": j_inner - j_int,
                "SEI intercalation overpotential [V]": eta_int,
                "SEI ion-transfer overpotential [V]": eta_ion,
                "SEI formation overpotential [V]": eta_form,
                "Lithium bound in SEI [mol]": deposit.amount(shell) * self.area,
                "Mobile lithium in SEI [mol]": mass.amount * self.area,
            }
        )
        return _Electrode(
            domain,
            particle,
            y_s,
            phi_s,
            phi_e,
            j_int,
            specific_area,
            c_max,
            U_cell,
            eta_int,
            flux_e=ION_TRANSFER.outward_flux(ELECTROLYTE, j_ion)
            + FORMATION.outward_flux(ELECTROLYTE, j_form),
            current_e=ION_TRANSFER.outward_current(ELECTROLYTE, j_ion)
            + FORMATION.outward_current(ELECTROLYTE, j_form),
            area_e=shell.outer_specific_area,
            porosity=porosity,
            porosity_rate=-shell.volume_fraction_rate,
        )

    # Defaults, so that pybamm.Simulation(model) works ---------------------------

    @property
    def default_parameter_values(self):
        if self.sei:
            from ..parameters.chen2020_net_sei import get_parameter_values
        elif self.phase_separating:
            from ..parameters.lfp_like_net import get_parameter_values
        else:
            from ..parameters.lgm50_net import get_parameter_values

        return pybamm.ParameterValues(get_parameter_values())

    @property
    def default_geometry(self):
        L_n = pybamm.Parameter("Negative electrode thickness [m]")
        L_s = pybamm.Parameter("Separator thickness [m]")
        L_p = pybamm.Parameter("Positive electrode thickness [m]")
        geometry = {
            **self.negative.geometry(0, L_n),
            **self.separator.geometry(L_n, L_n + L_s),
            **self.positive.geometry(L_n + L_s, L_n + L_s + L_p),
        }
        for name in ("negative", "positive"):
            particle = Domain.particle(f"{name} particle", f"r_{name[0]}")
            radius = pybamm.Parameter(f"{name.capitalize()} particle radius [m]")
            geometry |= particle.geometry(0, radius)
        if self.sei:
            geometry |= self.shell.geometry
        return pybamm.Geometry(geometry)

    @property
    def default_var_pts(self):
        var_pts = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}
        # particles that change phase have an interface to resolve
        var_pts |= {f"r_{name[0]}": 40 for name in self.phase_separating}
        return var_pts | ({"xi_n": 10} if self.sei else {})

    @property
    def default_submesh_types(self):
        return dict.fromkeys(self.default_geometry, pybamm.Uniform1DSubMesh)

    @property
    def default_spatial_methods(self):
        return {name: pybamm.FiniteVolume() for name in self.default_geometry}

    @property
    def default_solver(self):
        return pybamm.IDAKLUSolver()

    @property
    def default_quick_plot_variables(self):
        return [
            "Negative particle surface stoichiometry",
            "Electrolyte concentration [mol.m-3]",
            "Positive particle surface stoichiometry",
            "Interfacial current density [A.m-2]",
            "Electrolyte electrostatic potential [V]",
            "Voltage [V]",
        ]


class FullCellWithSEI(FullCell):
    """:class:`FullCell` with an SEI on the negative particles and measured
    properties by default: the cell of the paper, with the parameter set
    ``Chen2020_NET_SEI``. It takes the arguments of :class:`FullCell`."""

    def __init__(self, properties: str | Mapping[str, str] = "measured", **kwargs):
        super().__init__(properties=properties, sei=True, **kwargs)
