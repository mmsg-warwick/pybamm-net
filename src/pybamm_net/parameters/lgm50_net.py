"""LG M50 parameters fitted to the non-equilibrium-thermodynamics model."""

#: Redlich-Kister coefficients of the two active materials, A1 onwards.
A_GRAPHITE = (
    -23.162299605046353,
    20.175717864869302,
    -24.30496070141461,
    36.18798013339264,
    5.743474951076055,
    -44.28548713867187,
    -33.74734676317173,
    59.81012657447605,
    -15.486633970699474,
    58.85223636203655,
    -51.38144316416351,
    0.0,
    0.0,
)
A_NMC = (
    -0.7204392517791177,
    0.24996541907305891,
    0.04650810766122331,
    0.28749656655182027,
    -0.8696364878631258,
    -0.4838312910412557,
    0.7843559427218088,
    1.1916443905801064,
    -1.002114854679286,
)


def get_parameter_values():
    """
    Parameters of the LG M50 cell (graphite | NMC811) for
    :class:`pybamm_net.FullCell`, the cell without an SEI, with the values of
    the ``fullcell_fitted_NMC`` set of mmsg-warwick/parametrisation-NET (branch
    ``kawa_clean``) under the names that the model gives its parameters.

    The geometry and the maximum concentrations are those of Chen et al. (2020).
    The free energies of mixing of the active materials are Redlich-Kister
    fits, with 11 terms for graphite (A12 = A13 = 0) and 9 for the NMC. The
    initial occupancies are 0.96 and 0.1344, a cell at 4.21 V.

    The reference diffusivities of the particles and the exchange-current
    densities are starting points for a fit to a 1C discharge, not measured
    values. The diffusivities were fitted there with the flux of SEI 2 as it
    is printed, -c_max D0 y^2 (1 - y) grad mu, and are used here, without a
    new fit, in the law of the library, -c_max D0 y (1 - y) grad mu (see
    :class:`pybamm_net.constitutive.LatticeDiffusion`): the lithium of this
    cell diffuses faster than that of the fit, by the inverse of its
    occupancy. A reference diffusivity that is the function D0 y of the
    occupancy y gives the cell of the fit.

    The Gibbs energies of the two intercalation reactions are those of the
    reactions as the model writes them, away from the particle:
    Li|particle >> Li+|electrolyte + e-|particle. That set writes them towards
    the particle, so they have the other sign there.

    One value differs from that set: the upper voltage cut-off is 4.4 V and not
    4.2 V, because the cell starts at 4.21 V and the cut-off is an event here.
    """
    c_graphite = 29583.0
    c_nmc = 51765.0
    return {
        "chemistry": "lithium_ion",
        # cell
        "Negative electrode thickness [m]": 85.2e-6,
        "Separator thickness [m]": 12.0e-6,
        "Positive electrode thickness [m]": 75.6e-6,
        "Electrode height [m]": 0.065,
        "Electrode width [m]": 1.58,
        "Number of electrodes connected in parallel to make a cell": 1.0,
        "Number of cells connected in series to make a battery": 1.0,
        "Nominal cell capacity [A.h]": 5.0,
        "Current function [A]": 5.0,
        "Lower voltage cut-off [V]": 2.5,
        "Upper voltage cut-off [V]": 4.4,
        "Reference temperature [K]": 298.15,
        # negative electrode
        "Graphite particle radius [m]": 5.86e-6,
        "Negative electrode porosity": 0.25,
        "Negative electrode active material volume fraction": 0.75,
        "Negative electrode Bruggeman coefficient (electrolyte)": 1.5,
        "Negative electrode Bruggeman coefficient (graphite)": 1.5,
        # graphite
        "Maximum concentration in graphite [mol.m-3]": c_graphite,
        "Initial concentration in graphite [mol.m-3]": 0.96 * c_graphite,
        "Graphite conductivity [S.m-1]": 215.0,
        "Graphite reference diffusivity [m2.s-1]": 9.71e-15,
        "Graphite enthalpy parameter [-]": 0.2570044433,
        "Graphite entropy parameter [-]": 0.3735462618,
        **{
            f"Graphite Redlich-Kister coefficient {k} [-]": A
            for k, A in enumerate(A_GRAPHITE, start=1)
        },
        # Li|graphite >> Li+|electrolyte + e-|graphite
        "Negative intercalation exchange-current density [A.m-2]": 6.48,
        "Negative intercalation dimensionless reaction Gibbs energy [-]": 7.0356231776,
        "Negative intercalation charge-transfer coefficient [-]": 0.5,
        # separator
        "Separator porosity": 0.47,
        "Separator Bruggeman coefficient (electrolyte)": 1.5,
        # positive electrode
        "NMC particle radius [m]": 5.22e-6,
        "Positive electrode porosity": 0.335,
        "Positive electrode active material volume fraction": 0.665,
        "Positive electrode Bruggeman coefficient (electrolyte)": 1.5,
        "Positive electrode Bruggeman coefficient (NMC)": 1.5,
        # NMC
        "Maximum concentration in NMC [mol.m-3]": c_nmc,
        "Initial concentration in NMC [mol.m-3]": 0.1344 * c_nmc,
        "NMC conductivity [S.m-1]": 0.18,
        "NMC reference diffusivity [m2.s-1]": 6.61e-17,
        "NMC enthalpy parameter [-]": 30.435885697311218,
        "NMC entropy parameter [-]": 0.1342135707941803,
        **{
            f"NMC Redlich-Kister coefficient {k} [-]": A
            for k, A in enumerate(A_NMC, start=1)
        },
        # Li|NMC >> Li+|electrolyte + e-|NMC
        "Positive intercalation exchange-current density [A.m-2]": 3.42,
        "Positive intercalation dimensionless reaction Gibbs energy [-]": (
            156.30771036835705
        ),
        "Positive intercalation charge-transfer coefficient [-]": 0.5,
        # electrolyte
        "Maximum concentration in electrolyte [mol.m-3]": 16910.0,
        "Initial concentration in electrolyte [mol.m-3]": 1000.0,
        "Electrolyte reference diffusivity [m2.s-1]": 1.15e-10,
        "Charge mobility in electrolyte [m2.V-1.s-1]": 9.833e-9,
        "Transference number of Li+ in electrolyte": 0.2594,
        "Electrolyte solvation number [-]": 4.0,
    }
