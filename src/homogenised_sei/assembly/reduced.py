"""Reduced models of the SEI: one particle and its layer."""

import numpy as np
import pybamm

from ..constitutive import SolvationMixture
from ..constitutive.thermodynamics import F, R


class GrowthLimitedSEI(pybamm.BaseModel):
    """Model B of SEI 1, growth-limited, in dimensional form and for a
    spherical particle: one particle of the negative electrode at rest, with
    its layer, in an electrolyte of constant composition.

    The reactions are fast next to diffusion across the layer, so both faces
    are at equilibrium: the inner one with the particle, at the occupancy
    y_hat, and the outer one where ion transfer and formation balance, at
    y_eq. The profile between them is steady, and the lithium that diffuses
    along it is bound on arrival,

        dL/dt = V D c_max [G(y_hat) - G(y_eq)] / (nu L (1 + L / zeta)),

    with G the integral of the thermodynamic factor of the layer,
    nu = 1 + V c_max y_eq the lithium that leaves the particle per lithium
    bound (the new volume is filled to y_eq), and the last factor the
    curvature of the sphere. The particle is uniform and loses that lithium.
    The layer does not dissolve.

    The model reads the parameters of
    :class:`~homogenised_sei.assembly.FullCellWithSEI` with measured
    properties, and is a check on it: where its assumptions hold, the two grow
    the same layer. It is written for the ideal lattice, the default mixing
    function of the SEI there.
    """

    def __init__(self, name: str = "Growth-limited SEI (model B)"):
        super().__init__(name=name)
        T = pybamm.Parameter("Reference temperature [K]")
        radius = pybamm.Parameter("Negative particle radius [m]")
        c_max = pybamm.Parameter(
            "Maximum concentration in negative electrode [mol.m-3]"
        )
        c_sei = pybamm.Parameter("Maximum SEI concentration [mol.m-3]")
        molar_volume = pybamm.Parameter("SEI molar volume [m3.mol-1]")
        diffusivity = pybamm.Parameter("SEI reference diffusivity [m2.s-1]")
        thickness_init = pybamm.Parameter("Initial SEI thickness [m]")
        delta_g = {
            reaction: pybamm.Parameter(
                f"SEI {reaction} dimensionless reaction Gibbs energy [-]"
            )
            for reaction in ("ion-transfer", "electron-transfer", "formation")
        }
        c_tot = pybamm.Parameter("Maximum electrolyte concentration [mol.m-3]")
        electrolyte = SolvationMixture(
            pybamm.Parameter("Electrolyte solvation number [-]")
        )
        y_e = pybamm.Parameter("Initial concentration in electrolyte [mol.m-3]") / c_tot
        f_e_ref = electrolyte.f(
            pybamm.Parameter("Reference electrolyte concentration for OCP [mol.m-3]")
            / c_tot
        )

        thickness = pybamm.Variable("SEI thickness [m]", scale=thickness_init)
        y_s = pybamm.Variable("Negative particle stoichiometry")
        U_n = pybamm.FunctionParameter(
            "Negative electrode OCP [V]", {"Negative particle stoichiometry": y_s}
        )

        def occupancy_at(f):
            """The occupancy of an ideal lattice at which f(y) = f."""
            return 1 / (1 + np.exp(-f))

        def G(y):
            """Integral of the thermodynamic factor 1 / (1 - y)."""
            return -np.log(1 - y)

        # Inner face: intercalation and electron transfer both at equilibrium.
        # The Gibbs energy of intercalation at that face is that of the
        # electrode, f_e_ref - F U_ref / (R T), minus that of ion transfer.
        y_hat = occupancy_at(
            (
                delta_g["electron-transfer"]
                + f_e_ref
                - delta_g["ion-transfer"]
                - F * U_n / (R * T)
            )
            / 2
        )
        # Outer face: ion transfer and formation both at equilibrium
        solvent = electrolyte.species_log_activities(y_e)["solvent"]
        y_eq = occupancy_at(
            (delta_g["formation"] - delta_g["ion-transfer"] - solvent) / 2
        )
        nu = 1 + molar_volume * c_sei * y_eq
        curvature = 1 + thickness / radius
        delivered = diffusivity * c_sei * (G(y_hat) - G(y_eq)) / (thickness * curvature)
        bound = pybamm.maximum(delivered, 0) / nu  # [mol.m-2.s-1] of outer face

        self.rhs = {
            thickness: molar_volume * bound,
            y_s: -3 * curvature**2 * nu * bound / (radius * c_max),
        }
        self.initial_conditions = {
            thickness: thickness_init,
            y_s: pybamm.Parameter(
                "Initial concentration in negative electrode [mol.m-3]"
            )
            / c_max,
        }
        self.variables = {
            "Time [s]": pybamm.t,
            thickness.name: thickness,
            y_s.name: y_s,
            "SEI inner-face occupancy": y_hat,
            "SEI outer-face occupancy": y_eq,
            "SEI growth rate [m.s-1]": molar_volume * bound,
        }

    @property
    def default_parameter_values(self):
        from ..parameters.chen2020_net_sei import get_parameter_values

        return pybamm.ParameterValues(get_parameter_values())

    @property
    def default_solver(self):
        return pybamm.IDAKLUSolver(rtol=1e-9, atol=1e-11)
