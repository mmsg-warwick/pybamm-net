"""The SEI-free full cell: SEI 2, (G1)-(G11), with the SEI removed."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pybamm

from ..constitutive import (
    LatticeDiffusion,
    MeasuredDiffusion,
    MeasuredTwoCarrierTransport,
    MixingFunction,
    OCPMixingFunction,
    RedlichKister,
    SolvationMixture,
    TwoCarrierTransport,
    bound_events,
    bruggeman,
    from_ocp,
    occupancy,
)
from ..constitutive.effective import Rule
from ..constitutive.thermodynamics import F, R
from ..constitutive.variables import BOUND_MARGIN
from ..geometry import Domain, sphere_specific_area
from ..reactions import butler_volmer, gibbs_energy_from_ocp, overpotential
from ..reactions.sei2 import INTERCALATION
from ..species import Balance, ChargeBalance, Conservation, Exchange
from ..species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE

KINETICS = ("arcsinh", "explicit")
PROPERTIES = ("specific", "measured")
COMPONENTS = ("negative", "positive", "electrolyte")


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


class FullCell(pybamm.lithium_ion.BaseModel):
    """Homogenised non-equilibrium-thermodynamics model of a full cell without
    SEI: negative electrode, separator and positive electrode, with one
    intercalation reaction in each electrode.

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
        name: str = "SEI-free full cell",
    ):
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
        self.T = pybamm.Parameter("Reference temperature [K]")
        terms = {"negative": 13, "positive": 9}
        self.mixing = {
            **{
                name: (
                    from_ocp(self._ocp(name), self.T)
                    if self.properties[name] == "measured"
                    else RedlichKister.from_parameters(name.capitalize(), n)
                )
                for name, n in terms.items()
            },
            "electrolyte": SolvationMixture(
                pybamm.Parameter("Electrolyte solvation number [-]")
            ),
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
        U_n_init = self._equilibrium_potential("negative", y_e_init)
        phi_e_init = INTERCALATION.potential_across(ACTIVE_MATERIAL, 0.0, U_n_init)
        U_p_init = self._equilibrium_potential("positive", y_e_init)
        phi_s_p_init = INTERCALATION.potential_across(ELECTROLYTE, phi_e_init, U_p_init)
        negative = self._electrode(
            "negative",
            self.negative,
            y_e_n,
            phi_e_n,
            phi_s_init=pybamm.Scalar(0),
            # earthed at the current collector, insulated at the separator
            boundary_potentials={"left": pybamm.Scalar(0)},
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
        eps_e = self.cell.piecewise(
            *(pybamm.Parameter(f"{d.name.capitalize()} porosity") for d in self._macro)
        )
        efficiency = self.cell.piecewise(
            *(
                self._electrolyte_efficiency[d.name](
                    pybamm.Parameter(f"{d.name.capitalize()} porosity")
                )
                for d in self._macro
            )
        )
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
        area = self.cell.piecewise(negative.specific_area, 0, positive.specific_area)
        i_e = closure.current(y_e, phi_e, efficiency)
        self.conservation.add(
            Balance(
                ELECTROLYTE,
                self.cell,
                y_e,
                closure.gradient_coefficient(y_e, efficiency),
                site_concentration=c_tot,
                volume_fraction=eps_e,
                exchanges=[Exchange(INTERCALATION.outward_flux(ELECTROLYTE, j), area)],
                drift=closure.drift(i_e),
            )
        )
        self.conservation.add_charge(
            ChargeBalance(
                ELECTROLYTE,
                self.cell,
                phi_e,
                closure.conductivity(y_e, efficiency),
                exchanges=[
                    Exchange(INTERCALATION.outward_current(ELECTROLYTE, j), area)
                ],
                drift=closure.diffusion_current(y_e, efficiency),
            )
        )

        # Discharge capacity
        Q = pybamm.Variable("Discharge capacity [A.h]")

        self.rhs = {**self.conservation.rhs, Q: current / 3600}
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
                "Total lithium [mol]": lithium_s + lithium_e,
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

    def _equilibrium_potential(self, name: str, y_e, y_s=None):
        """Equilibrium potential of the intercalation reaction of an electrode
        [V]; at its initial stoichiometry unless ``y_s`` is given."""
        Name = name.capitalize()
        if y_s is None:
            y_s = pybamm.Parameter(
                f"Initial concentration in {name} electrode [mol.m-3]"
            ) / pybamm.Parameter(f"Maximum concentration in {name} electrode [mol.m-3]")
        mixing = self.mixing[name]
        if isinstance(mixing, OCPMixingFunction):
            delta_g = gibbs_energy_from_ocp(mixing.U_ref, self.f_e_ref, self.T)
        else:
            delta_g = pybamm.Parameter(
                f"{Name} electrode dimensionless reaction Gibbs energy [-]"
            )
        f = {
            ACTIVE_MATERIAL.name: self.mixing[name].f(y_s),
            ELECTROLYTE.name: self.mixing["electrolyte"].f(y_e),
        }
        return INTERCALATION.equilibrium_potential(delta_g, f, self.T)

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

        # Kinetics
        U = self._equilibrium_potential(name, y_e, y_surf)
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
        if self.properties[name] == "measured":
            diffusion = MeasuredDiffusion(
                c_max,
                lambda y: pybamm.FunctionParameter(
                    f"{Name} particle diffusivity [m2.s-1]",
                    {f"{Name} particle stoichiometry": y, "Temperature [K]": self.T},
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
                exchanges=[Exchange(INTERCALATION.outward_flux(ACTIVE_MATERIAL, j))],
            )
        )
        self.initial_conditions[y_s] = (
            pybamm.Parameter(f"Initial concentration in {name} electrode [mol.m-3]")
            / c_max
        )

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
        return _Electrode(
            domain, particle, y_s, phi_s, phi_e, j, specific_area, c_max, U, eta
        )

    # Defaults, so that pybamm.Simulation(model) works ---------------------------

    @property
    def default_parameter_values(self):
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
        return pybamm.Geometry(geometry)

    @property
    def default_var_pts(self):
        return {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}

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
