"""An LFP-like cell for the NET model: graphite against a positive electrode
whose active material changes phase."""

import numpy as np
import pybamm

from ..constitutive import SolvationMixture
from ..reactions import gibbs_energy_from_ocp
from . import chen2020_net

#: Entries of PyBaMM's ``Prada2013`` set (an LFP cell) taken as they are.
FROM_PRADA2013 = (
    "Maximum concentration in positive electrode [mol.m-3]",
    "Initial concentration in positive electrode [mol.m-3]",
    "Positive particle radius [m]",
    "Positive electrode porosity",
    "Positive electrode active material volume fraction",
    "Positive electrode conductivity [S.m-1]",
    "Positive electrode Bruggeman coefficient (electrolyte)",
    "Positive electrode Bruggeman coefficient (electrode)",
    "Positive electrode exchange-current density [A.m-2]",
)


def get_parameter_values():
    """
    Parameters of a cell with a graphite negative electrode and an LFP-like
    positive electrode, for

        FullCell(
            properties={"negative": "measured", "electrolyte": "measured"},
            phase_separating="positive",
        )

    It is an example of a material that changes phase, not a cell that has
    been measured or fitted.

    **As in ``Chen2020_NET``**, unchanged: the negative electrode (graphite,
    with its measured open-circuit potential, diffusivity and exchange-current
    density), the separator, the electrolyte, the area of the cell and the
    temperature.

    **From a source**, PyBaMM's ``Prada2013`` set for an LFP cell (Prada et
    al. 2013, with the open-circuit potential of Afshar et al. 2017 and the
    exchange-current density of Kashkooli et al. 2017), the entries of
    :data:`FROM_PRADA2013`: the maximum and initial concentrations, the
    particle radius (50 nm), the porosity and the volume fraction of active
    material, the conductivity, the Bruggeman coefficients and the
    exchange-current density. Two more come from it with an interpretation:

    * "Positive particle reference diffusivity [m2.s-1]" is its particle
      diffusivity, 5.9e-18 m2/s. There it is a Fickian diffusivity; here it is
      D0 in the flux -c_max D0 y (1 - y) grad mu.
    * "Positive electrode dimensionless reaction Gibbs energy [-]" puts the
      potential of the two-phase state, where mu = 0, at the open-circuit
      potential of that set at half filling, 3.3976 V against lithium at the
      reference concentration of the electrolyte.

    **Illustrative**, chosen here and not taken from a source:

    * "Positive electrode interaction parameter [-]", -4.5: a lattice gas with
      a wide miscibility gap, from y = 0.012 to 0.988. Phase-field models of
      LiFePO4 use regular solutions of about this strength.
    * "Positive particle gradient length [m]", 3 nm: an interface about 3 nm
      wide, a few lattice spacings. It needs 40 points in a particle.
    * "Positive electrode thickness [m]", 175 um, so that the positive
      electrode holds 4 A.h and is the smaller of the two; "Nominal cell
      capacity [A.h]" is that.
    * The voltage cut-offs, 3.0 and 3.5 V: between them the stoichiometry of
      the lattice gas stays away from 0 and 1, where its potential diverges.
    """
    values = chen2020_net.get_parameter_values()
    prada = pybamm.parameter_sets["Prada2013"]
    for name in ("OCP [V]", "OCP entropic change [V.K-1]"):
        del values[f"Positive electrode {name}"]
    del values["Positive particle diffusivity [m2.s-1]"]
    values.update({name: prada[name] for name in FROM_PRADA2013})

    # The potential of the two-phase state, against lithium in the reference
    # electrolyte
    T = values["Reference temperature [K]"]
    plateau = float(prada["Positive electrode OCP [V]"](np.array(0.5)))
    electrolyte = SolvationMixture(values["Electrolyte solvation number [-]"])
    y_e_ref = (
        values["Reference electrolyte concentration for OCP [mol.m-3]"]
        / values["Maximum electrolyte concentration [mol.m-3]"]
    )
    values.update(
        {
            "Positive particle reference diffusivity [m2.s-1]": prada[
                "Positive particle diffusivity [m2.s-1]"
            ],
            "Positive electrode dimensionless reaction Gibbs energy [-]": float(
                gibbs_energy_from_ocp(plateau, electrolyte.f(y_e_ref), T)
            ),
            "Positive electrode interaction parameter [-]": -4.5,
            "Positive particle gradient length [m]": 3e-9,
            "Positive electrode thickness [m]": 1.75e-4,
            "Nominal cell capacity [A.h]": 4.0,
            "Current function [A]": 4.0,
            "Lower voltage cut-off [V]": 3.0,
            "Upper voltage cut-off [V]": 3.5,
        }
    )
    return values
