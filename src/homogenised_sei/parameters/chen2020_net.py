"""LG M50 parameters of Chen et al. (2020), as measured, for the NET model."""

import pybamm


def get_parameter_values():
    """
    Parameters of the LG M50 cell (graphite | NMC811) with measured property
    functions, for ``FullCell(properties="measured")``.

    Everything measured is PyBaMM's ``Chen2020`` set, unchanged and under its
    names: the geometry, the open-circuit potentials, the particle
    diffusivities, the exchange-current densities and the electrolyte
    conductivity and diffusivity of Nyman et al. (2008).

    Three entries are added, which the measurements do not give and the
    thermodynamics needs:

    * "Maximum electrolyte concentration [mol.m-3]", the total concentration of
      sites. The solvent of Nyman et al. (2008), EC:EMC 3:7 by weight, holds
      11.0 mol/l (densities 1.321 and 1.006 g/cm3, molar masses 88.06 and
      104.1 g/mol), and the salt adds its two ions at 1 mol/l.
    * "Electrolyte solvation number [-]", zero: an ideal electrolyte, which is
      what the thermodynamic factor of 1 in ``Chen2020`` means.
    * "Reference electrolyte concentration for OCP [mol.m-3]", the 1 mol/l at
      which the open-circuit potentials hold.

    These are the choices of the paper code (``full_system_sei``), so that this
    set, with its exchange-current densities made constant, is that cell
    without the SEI; see :func:`homogenised_sei.parameters.from_full_system_sei`.
    """
    values = dict(pybamm.parameter_sets["Chen2020"])
    c_e_init = values["Initial concentration in electrolyte [mol.m-3]"]
    values.update(
        {
            "Maximum electrolyte concentration [mol.m-3]": 11000.0 + 2 * c_e_init,
            "Electrolyte solvation number [-]": 0.0,
            "Reference electrolyte concentration for OCP [mol.m-3]": c_e_init,
        }
    )
    return values
