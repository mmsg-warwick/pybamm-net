"""LG M50 parameters of Chen et al. (2020) with an SEI on the negative
particles, for the NET model: the cell of the paper."""

import numpy as np
import pybamm

from ..constitutive import (
    LatticeGas,
    SolvationMixture,
    transference_number_without_coupling,
)
from ..constitutive.thermodynamics import F, R
from ..reactions import gibbs_energy_from_ocp, log_activities
from ..reactions.sei2 import (
    ELECTRON_TRANSFER,
    FORMATION,
    ION_TRANSFER,
    reference_gibbs_energies,
)
from ..species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE, SEI
from . import chen2020_net


def get_parameter_values():
    """
    Parameters of the LG M50 cell (graphite | NMC811) with an SEI, for
    ``FullCellWithSEI``.

    The cell is the ``Chen2020_NET`` set, with two changes that the layer
    brings:

    * "Negative electrode porosity" is what the particles and their initial
      layers leave, 1 - eps_s (1 + L0 / R)^3 = 0.24808, where Chen et al. have
      0.25 = 1 - eps_s.
    * The exchange-current densities of the two intercalation reactions are
      constants, the correlations of Chen et al. at the initial state: at the
      inner face of the layer the reaction no longer sees the electrolyte, and
      the equilibrium potentials carry the dependence on composition.

    The values of the SEI are those of the paper (Manmi, Pohl, Landstorfer and
    Brosa Planella, the full system for spherical particles):

    * thickness of 5 nm and molar volume from the SEI of PyBaMM's ``Chen2020``
      set, the molar volume per lithium bound, which is half of that per
      formula unit of a product with two;
    * reference diffusivity of 1e-20 m2/s from the same set;
    * site concentration and conductivity fitted there to LG M50 cells stored
      for two years: the capacity they lose and the resistance they gain;
    * the transference number from the diffusivity and the conductivity, for
      a layer whose two carriers do not drag each other;
    * ion transfer as fast as intercalation, and formation 1e-4 of it.

    The Gibbs energies come from a reference state, with
    :func:`~homogenised_sei.reactions.sei2.reference_gibbs_energies`: the
    initial one, with the layer half occupied, at which ion transfer and
    intercalation are at equilibrium and formation is 6 RT/F above ion
    transfer.
    """
    values = chen2020_net.get_parameter_values()
    T = values["Reference temperature [K]"]
    c_e = values["Initial concentration in electrolyte [mol.m-3]"]

    # The cell
    eps_s = values["Negative electrode active material volume fraction"]
    radius = values["Negative particle radius [m]"]
    thickness = 5e-9
    exchange = {}
    for name in ("negative", "positive"):
        Name = name.capitalize()
        c_max = values[f"Maximum concentration in {name} electrode [mol.m-3]"]
        j0 = values[f"{Name} electrode exchange-current density [A.m-2]"](
            c_e,
            values[f"Initial concentration in {name} electrode [mol.m-3]"],
            c_max,
            T,
        )
        exchange[name] = _number(j0)

    # The layer
    y_sei = 0.5
    c_sei = 1000.0
    diffusivity = 1e-20
    molar_conductivity = 7.5e-5 / (c_sei * y_sei)  # 7.5e-5 S/m when half occupied

    # Gibbs energies from the initial state
    c_tot = values["Maximum electrolyte concentration [mol.m-3]"]
    y_e = values["Reference electrolyte concentration for OCP [mol.m-3]"] / c_tot
    electrolyte = SolvationMixture(values["Electrolyte solvation number [-]"])
    sto = (
        values["Initial concentration in negative electrode [mol.m-3]"]
        / values["Maximum concentration in negative electrode [mol.m-3]"]
    )
    U_ref = float(values["Negative electrode OCP [V]"](np.array(sto)))
    f_ref = {
        # the open-circuit potential at the reference state is its own
        # reference, so the mixing function of the particle vanishes there
        ACTIVE_MATERIAL.name: 0.0,
        ELECTROLYTE.name: log_activities(ELECTROLYTE, electrolyte, y_e),
        SEI.name: log_activities(SEI, LatticeGas(), y_sei),
    }
    delta_g = reference_gibbs_energies(
        gibbs_energy_from_ocp(U_ref, electrolyte.f(y_e), T),
        f_ref,
        formation_affinity=6 * R * T / F,
        T=T,
    )

    values.update(
        {
            "Negative electrode porosity": 1 - eps_s * (1 + thickness / radius) ** 3,
            "Negative electrode exchange-current density [A.m-2]": exchange["negative"],
            "Positive electrode exchange-current density [A.m-2]": exchange["positive"],
            "Maximum SEI concentration [mol.m-3]": c_sei,
            "Initial SEI occupancy [-]": y_sei,
            "Initial SEI thickness [m]": thickness,
            "SEI molar volume [m3.mol-1]": 9.585e-5 / 2,
            "SEI reference diffusivity [m2.s-1]": diffusivity,
            "Charge mobility in the SEI [m2.V-1.s-1]": molar_conductivity / F,
            "SEI cation transference number": transference_number_without_coupling(
                diffusivity, molar_conductivity, T
            ),
            "SEI ion-transfer exchange-current density [A.m-2]": exchange["negative"],
            "SEI formation exchange-current density [A.m-2]": 1e-4
            * exchange["negative"],
            "SEI ion-transfer dimensionless reaction Gibbs energy [-]": float(
                delta_g[ION_TRANSFER.name]
            ),
            "SEI electron-transfer dimensionless reaction Gibbs energy [-]": float(
                delta_g[ELECTRON_TRANSFER.name]
            ),
            "SEI formation dimensionless reaction Gibbs energy [-]": float(
                delta_g[FORMATION.name]
            ),
        }
    )
    return values


def _number(value) -> float:
    """A number from what a function of PyBaMM's parameter sets returns."""
    return float(value.evaluate() if isinstance(value, pybamm.Symbol) else value)
