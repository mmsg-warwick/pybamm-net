"""LG M50 parameters with a layer of SEI on the negative particles."""

import numpy as np

from ..constitutive import (
    LatticeGas,
    RedlichKister,
    SolvationMixture,
    transference_number_without_coupling,
)
from ..constitutive.thermodynamics import F
from . import lgm50_net

#: By how much formation is above ion transfer at the initial state, in units
#: of R T / F: about 0.15 V at room temperature.
FORMATION_AFFINITY = 6.0


def get_parameter_values():
    """
    Parameters of the LG M50 cell for :class:`pybamm_net.FullCellWithSEI`:
    those of ``LGM50_NET`` with a layer on the negative particles, under the
    names that the model gives its parameters.

    The layer is that of Manmi, Pohl, Landstorfer and Brosa Planella, and its
    values are illustrative, not fitted. It starts 5 nm thick and half occupied
    by lithium ions, which diffuse slowly (1e-20 m2.s-1) in a layer that
    conducts 7.5e-5 S.m-1 as it starts. Its two carriers do not drag each
    other, which gives the transference number from the other two. Each mole
    of the product takes up half the molar volume of lithium ethylene
    dicarbonate, which binds two lithium. Ion transfer is as fast as
    intercalation, and formation 1e-4 of it.

    The porosity of the negative electrode is the one with the layer at its
    initial thickness.

    Only sums of the Gibbs energies of the reactions over a path are measured:
    intercalation through the layer is intercalation at its inner face and
    then ion transfer, and the two add up to the energy of intercalation
    without the layer. The rest is fixed by the initial state, at which

    * ion transfer is at equilibrium with the layer at the potential of the
      electrolyte;
    * intercalation at the inner face is at equilibrium, and so is electron
      transfer;
    * formation is ``FORMATION_AFFINITY`` R T / F above ion transfer.
    """
    values = lgm50_net.get_parameter_values()
    T = values["Reference temperature [K]"]
    c_sei, y_sei = 1000.0, 0.5
    diffusivity, conductivity = 1e-20, 7.5e-5
    molar_conductivity = conductivity / (c_sei * y_sei)
    j0 = values.pop("Negative intercalation exchange-current density [A.m-2]")
    without_layer = values.pop(
        "Negative intercalation dimensionless reaction Gibbs energy [-]"
    )
    del values["Negative intercalation charge-transfer coefficient [-]"]

    # Logarithms of the activities at the initial state
    graphite = RedlichKister(
        A=lgm50_net.A_GRAPHITE,
        gamma=values["Graphite enthalpy parameter [-]"],
        omega=values["Graphite entropy parameter [-]"],
    )
    liquid = SolvationMixture(values["Electrolyte solvation number [-]"])
    y_e = (
        values["Initial concentration in electrolyte [mol.m-3]"]
        / values["Maximum concentration in electrolyte [mol.m-3]"]
    )
    f_graphite = graphite.f(
        values["Initial concentration in graphite [mol.m-3]"]
        / values["Maximum concentration in graphite [mol.m-3]"]
    )
    f_e = liquid.f(y_e)
    f_solvent = np.log(1 - 2 * y_e)  # the free solvent
    f_sei = LatticeGas(beta=0.0).f(y_sei)

    # Li+|SEI >> Li+|electrolyte, at equilibrium without a step of potential
    ion_transfer = f_sei - f_e
    # Li|graphite >> Li+|SEI + e-|graphite
    inner = without_layer - ion_transfer
    # e-|SEI >> e-|graphite, at equilibrium where intercalation at the inner
    # face is; the electrons of the layer are as many as its ions
    electron_transfer = inner + 2 * f_sei - f_graphite
    # Li+|electrolyte + solvent|electrolyte + e-|SEI >> SEI product, which
    # runs this way only
    formation = (f_e + f_solvent + f_sei) - FORMATION_AFFINITY

    return values | {
        # SEI
        "Maximum concentration in SEI [mol.m-3]": c_sei,
        "Initial concentration in SEI [mol.m-3]": y_sei * c_sei,
        "Initial SEI thickness [m]": 5e-9,
        "Molar volume of SEI product in SEI [m3.mol-1]": 9.585e-5 / 2,
        "SEI lattice-gas interaction parameter [-]": 0.0,
        "SEI reference diffusivity [m2.s-1]": diffusivity,
        "Charge mobility in SEI [m2.V-1.s-1]": molar_conductivity / F,
        "Transference number of Li+ in SEI": float(
            transference_number_without_coupling(diffusivity, molar_conductivity, T)
        ),
        # Li|graphite >> Li+|SEI + e-|graphite
        "SEI intercalation exchange-current density [A.m-2]": j0,
        "SEI intercalation dimensionless reaction Gibbs energy [-]": float(inner),
        "SEI intercalation charge-transfer coefficient [-]": 0.5,
        # e-|SEI >> e-|graphite, at equilibrium
        "Electron transfer dimensionless reaction Gibbs energy [-]": float(
            electron_transfer
        ),
        # Li+|SEI >> Li+|electrolyte
        "Ion transfer exchange-current density [A.m-2]": j0,
        "Ion transfer dimensionless reaction Gibbs energy [-]": float(ion_transfer),
        "Ion transfer charge-transfer coefficient [-]": 0.5,
        # Li+|electrolyte + solvent|electrolyte + e-|SEI >> SEI product
        "Formation exchange-current density [A.m-2]": 1e-4 * j0,
        "Formation dimensionless reaction Gibbs energy [-]": float(formation),
        "Formation charge-transfer coefficient [-]": 0.5,
    }
