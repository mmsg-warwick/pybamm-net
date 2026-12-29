"""An LFP-like cell: graphite against an active material that separates into
two phases. Illustrative values, not a cell that has been measured or fitted."""

import numpy as np

from ..constitutive import SolvationMixture
from ..constitutive.thermodynamics import F, R
from . import lgm50_net

#: Potential of the two-phase state against lithium [V]: the open-circuit
#: potential of PyBaMM's ``Prada2013`` set at half filling.
TWO_PHASE_POTENTIAL = 3.3976

#: Concentration of the electrolyte at which that potential holds [mol.m-3].
REFERENCE_CONCENTRATION = 1000.0


def exchange_current_density(c_s, c_e, T):
    """Exchange-current density of Li|LFP >> Li+|electrolyte + e-|LFP [A.m-2]
    (Kashkooli et al. 2017, as in PyBaMM's ``Prada2013`` set), from the
    concentrations of lithium at the surface of the particle and of the ions
    in the electrolyte [mol.m-3] and the temperature [K]."""
    m_ref = 6e-7  # [(A.m-2)(m3.mol-1)^1.5]
    c_max = 22806.0
    arrhenius = np.exp(39570 / R * (1 / 298.15 - 1 / T))
    return m_ref * arrhenius * c_e**0.5 * c_s**0.5 * (c_max - c_s) ** 0.5


def get_parameter_values():
    """
    Parameters of a cell with a graphite negative electrode and an LFP-like
    positive electrode, whose active material, the phase "LFP", has the law
    of mixing :class:`pybamm_net.CahnHilliard`. The notebook
    examples/07-a-phase-separating-electrode.ipynb builds the cell.

    It is an example of a material that separates into two phases, not a
    cell that has been measured or fitted.

    **As in ``LGM50_NET``**, unchanged: the negative electrode (graphite and
    its intercalation reaction), the separator, the electrolyte, the area of
    the cell and the temperature.

    **From a source**, PyBaMM's ``Prada2013`` set for an LFP cell (Prada et
    al. 2013, with the open-circuit potential of Afshar et al. 2017 and the
    exchange-current density of Kashkooli et al. 2017): the maximum and
    initial concentrations, the radius of the particles (50 nm), the porosity
    and the volume fraction of active material, the conductivity, the
    Bruggeman coefficients and the exchange-current density. Two more come
    from it with an interpretation:

    * "LFP reference diffusivity [m2.s-1]" is its particle diffusivity,
      5.9e-18 m2/s. There it is a Fickian diffusivity; here it is D0 in the
      flux -c_max D0 y (1 - y) grad mu, the diffusivity of one lithium on an
      empty lattice.
    * "Positive intercalation dimensionless reaction Gibbs energy [-]" puts
      the potential of the two-phase state, where mu = 0, at the open-circuit
      potential of that set at half filling, 3.3976 V against lithium in an
      electrolyte of 1000 mol.m-3.

    **Illustrative**, chosen here and not taken from a source:

    * "LFP lattice-gas interaction parameter [-]", -4.5: a lattice gas with a
      wide miscibility gap, from an occupancy of 0.012 to 0.988. Phase-field
      models of LiFePO4 use regular solutions of about this strength.
    * "LFP gradient length [m]", 3 nm: an interface about 3 nm wide, a few
      lattice spacings. It needs 40 points along the radius of a particle,
      which is what the model takes by default.
    * "Positive electrode thickness [m]", 175 um, so that the positive
      electrode holds 4 A.h and is the smaller of the two; "Nominal cell
      capacity [A.h]" is that.
    * The voltage cut-offs, 3.0 and 3.5 V: between them the occupancy of the
      lattice gas stays away from 0 and 1, where its potential diverges.
    """
    values = {
        name: value
        for name, value in lgm50_net.get_parameter_values().items()
        if "NMC" not in name and "Positive intercalation" not in name
    }
    T = values["Reference temperature [K]"]
    electrolyte = SolvationMixture(values["Electrolyte solvation number [-]"])
    y_e_ref = (
        REFERENCE_CONCENTRATION
        / values["Maximum concentration in electrolyte [mol.m-3]"]
    )
    c_max = 22806.0
    return values | {
        "Positive electrode thickness [m]": 1.75e-4,
        "Nominal cell capacity [A.h]": 4.0,
        "Current function [A]": 4.0,
        "Lower voltage cut-off [V]": 3.0,
        "Upper voltage cut-off [V]": 3.5,
        # positive electrode: LFP-like
        "LFP particle radius [m]": 5e-8,
        "Positive electrode porosity": 0.426,
        "Positive electrode active material volume fraction": 0.374,
        "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,
        "Positive electrode Bruggeman coefficient (LFP)": 1.5,
        "Maximum concentration in LFP [mol.m-3]": c_max,
        "Initial concentration in LFP [mol.m-3]": 86.6628,
        "LFP conductivity [S.m-1]": 0.33795074,
        "LFP reference diffusivity [m2.s-1]": 5.9e-18,
        "LFP lattice-gas interaction parameter [-]": -4.5,
        "LFP gradient length [m]": 3e-9,
        # Li|LFP >> Li+|electrolyte + e-|LFP
        "Positive intercalation exchange-current density [A.m-2]": (
            exchange_current_density
        ),
        "Positive intercalation dimensionless reaction Gibbs energy [-]": float(
            F * TWO_PHASE_POTENTIAL / (R * T) - electrolyte.f(y_e_ref)
        ),
        "Positive intercalation charge-transfer coefficient [-]": 0.5,
    }
