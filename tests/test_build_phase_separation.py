"""A cell with an active material that separates into two phases, built from
its definition with the law of mixing CahnHilliard. The balance along the
chemical potential and the gradient energy are tested on one particle in
tests/test_phase_separation.py."""

import numpy as np
import pybamm
import pytest
from test_build_porous_stack import (
    DEFAULTS,
    NEGATIVE,
    SEPARATOR,
    Li,
    Li_ion,
    anion,
    e,
    electrolyte,
    graphite,
    lattice,
    solid,
    solvent,
)
from test_build_sei import SEI_LAWS, sei, with_sei
from test_build_sei import graphite as coated_graphite

import pybamm_net as net
from pybamm_net import constitutive as laws_of
from pybamm_net.builder.physics import log_activity
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.parameters import lgm50_net

BETA, LENGTH = -4.5, 3e-9
C_MAX = 22806.0  # [mol.m-3]
LATTICE_GAS = laws_of.LatticeGas(BETA)
SPINODAL, BINODAL = LATTICE_GAS.spinodal(), LATTICE_GAS.binodal()
POINTS = {"x_negative_electrode": 8, "x_separator": 4, "x_positive_electrode": 8}
MU = "LFP dimensionless chemical potential of Li [-]"
LITHIUM = (
    "Total Li in LFP [mol]",
    "Total Li in graphite [mol]",
    "Total Li+ in electrolyte [mol]",
)

lfp = net.Phase("LFP", [lattice, Li, e])
POSITIVE = net.PorousLayer("positive electrode", [lfp, electrolyte])
REACTIONS = (
    net.Reaction(
        "negative intercalation", graphite[Li] >> electrolyte[Li_ion] + graphite[e]
    ),
    net.Reaction("positive intercalation", lfp[Li] >> electrolyte[Li_ion] + lfp[e]),
)


def cell(mixing=net.CahnHilliard):
    """Graphite against an active material with the given law of mixing."""
    laws = {
        graphite: solid(13),
        lfp: net.PhaseLaws(
            mixing=mixing(Li, lattice),
            transport=[
                net.LatticeDiffusion(Li),
                net.Conduction(e),
                net.Immobile(lattice),
            ],
        ),
        electrolyte: net.PhaseLaws(
            mixing=net.SolvationMixture(solvent, Li_ion, anion),
            transport=net.TwoCarrierTransport(Li_ion, anion, medium=solvent),
        ),
    }
    return net.Model(
        geometry=net.Stack(NEGATIVE, SEPARATOR, POSITIVE),
        reactions=REACTIONS,
        constitutive=net.Constitutive(laws, defaults=DEFAULTS),
        representation=net.Multiscale(
            {
                graphite: net.Spheres(micro=[Li], macro=[e]),
                lfp: net.Spheres(micro=[Li], macro=[e]),
                electrolyte: net.EffectiveMedium(macro=[Li_ion, anion]),
            }
        ),
        terminals=(graphite[e], lfp[e]),
    )


def parameter_values(beta=BETA, length=LENGTH):
    """Illustrative values: the cell of ``LGM50_NET`` with particles of 50 nm
    of a lattice gas in its positive electrode, whose two-phase state is at
    3.4 V against lithium."""
    values = {
        name: value
        for name, value in lgm50_net.get_parameter_values().items()
        if "NMC" not in name
    }
    T = values["Reference temperature [K]"]
    f_ref = float(laws_of.SolvationMixture(4.0).f(1000.0 / 16910.0))
    values |= {
        "LFP particle radius [m]": 5e-8,
        "Positive electrode porosity": 0.426,
        "Positive electrode active material volume fraction": 0.374,
        "Positive electrode Bruggeman coefficient (LFP)": 1.5,
        "Positive electrode thickness [m]": 1.75e-4,
        "Maximum concentration in LFP [mol.m-3]": C_MAX,
        "Initial concentration in LFP [mol.m-3]": 0.02 * C_MAX,
        "LFP conductivity [S.m-1]": 0.338,
        "LFP reference diffusivity [m2.s-1]": 5.9e-18,
        "LFP lattice-gas interaction parameter [-]": beta,
        "Positive intercalation exchange-current density [A.m-2]": 0.1,
        "Positive intercalation dimensionless reaction Gibbs energy [-]": (
            F * 3.4 / (R * T) - f_ref
        ),
        "Nominal cell capacity [A.h]": 4.0,
        "Current function [A]": 4.0,
        "Lower voltage cut-off [V]": 2.5,
        "Upper voltage cut-off [V]": 3.8,
    }
    if length is not None:
        values["LFP gradient length [m]"] = length
    return pybamm.ParameterValues(values)


def simulation(model, values, radial_points=None, experiment=None):
    points = dict(model.default_var_pts) | POINTS
    if radial_points is not None:
        points["r_LFP_particle"] = radial_points
    return pybamm.Simulation(
        model,
        parameter_values=values,
        var_pts=points,
        experiment=experiment,
        solver=pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10),
    )


@pytest.fixture(scope="module")
def built():
    return cell()


@pytest.fixture(scope="module")
def rested(built):
    """Half of a slow discharge, and a rest long enough for the particles to
    come to equilibrium with each other through the electrolyte. After 20
    hours two particles still hold both phases, and one grows at the cost of
    the other, driven by the difference of their curvatures: it takes about
    200 hours."""
    experiment = pybamm.Experiment(
        ["Discharge at C/5 for 2 hours", "Rest for 200 hours"]
    )
    return simulation(built, parameter_values(), experiment=experiment).solve()


# What is built ------------------------------------------------------------------


def test_the_law_is_a_lattice_gas_with_a_gradient_length(built):
    law = net.CahnHilliard(Li, lattice)
    assert law.compositions == (Li,)
    assert law.filler == lattice
    assert law.carries_volume == (lattice,)
    described = built.describe_parameters()
    # the parameter of the lattice gas has the name that LatticeGas gives it
    assert "LFP lattice-gas interaction parameter [-]" in described
    assert (
        "LFP lattice-gas interaction parameter [-]"
        in cell(net.LatticeGas).describe_parameters()
    )
    assert "LFP gradient length [m]" in described
    assert "LFP gradient length [m]" not in cell(net.LatticeGas).describe_parameters()
    # the transport is that of any lattice: nothing new
    assert "LFP reference diffusivity [m2.s-1]" in described


def test_the_chemical_potential_is_an_unknown_of_the_particles(built):
    mu = built.variables[MU]
    assert mu in built.algebraic
    assert mu.domain == ["LFP particle"]
    assert f"LFP surface {MU.removeprefix('LFP ')}" in built.variables
    # graphite, which does not separate, has none
    assert not any(
        "Graphite dimensionless chemical" in name for name in built.variables
    )
    # a particle with an interface is given the points to resolve it
    assert built.default_var_pts["r_LFP_particle"] == 40
    assert built.default_var_pts["r_graphite_particle"] == 20


def test_log_activity_takes_the_potential_where_it_is_given(built):
    resolved = built.definition.laws(lfp)
    f = log_activity(lfp[Li], resolved, LATTICE_GAS, 0.3)
    assert f == pytest.approx(float(LATTICE_GAS.f(0.3)))
    assert log_activity(lfp[Li], resolved, LATTICE_GAS, 0.3, potential=1.2) == 1.2
    # the electrons and the lattice have no mixing term, with it or without
    for species in (e, lattice):
        assert log_activity(lfp[species], resolved, LATTICE_GAS, 0.3, 1.2) == 0.0


# Against the lattice gas ---------------------------------------------------------


def test_without_a_gap_or_a_gradient_energy_it_is_the_lattice_gas():
    # One phase (an interaction parameter above -2) and l = 0: the potential is
    # the mixing function, and the cell is that of LatticeGas, discretised in
    # another way. The two voltages meet as the particles are refined.
    values = parameter_values(beta=1.0, length=0.0)
    times = np.linspace(0, 1800, 50)
    gaps = []
    for points in (20, 40, 80):
        voltages = [
            simulation(cell(mixing), values, points).solve([0, 1800])["Voltage [V]"](
                times
            )
            for mixing in (net.LatticeGas, net.CahnHilliard)
        ]
        gaps.append(np.abs(voltages[1] - voltages[0]).max())
    # 0.02 mV with 20 points, and of second order
    assert gaps[0] < 1e-4
    assert gaps[1] < gaps[0] / 3.5
    assert gaps[2] < gaps[1] / 3.5


# A cell that separates -----------------------------------------------------------


def test_lithium_is_conserved_through_the_separation(rested):
    assert rested.termination == "final time"
    assert rested.t[-1] == pytest.approx(202 * 3600)
    y = rested["LFP occupancy of Li"].entries
    # the electrode starts in one phase and ends in two
    assert np.ptp(y[:, :, 0]) < 1e-12
    assert np.ptp(y[:, :, -1]) > 0.97
    total = sum(rested[name].entries for name in LITHIUM)
    np.testing.assert_allclose(total, total[0], rtol=1e-12)


def test_the_particles_separate_into_the_binodal(rested):
    y = rested["LFP occupancy of Li"].entries[:, :, -1]
    # no particle is left inside the spinodal: each is in one of the two phases,
    # but for the interface of those that hold both
    inside = (y > SPINODAL[0]) & (y < SPINODAL[1])
    assert inside.sum(axis=0).max() <= 3
    # some particles are lithium-poor, some lithium-rich, and they are not
    # ordered along the electrode: it fills from both of its ends
    mean = y.mean(axis=0)
    assert (mean < 0.05).sum() >= 2
    assert (mean > 0.95).sum() >= 2
    # the two phases are those of the common tangent, shifted by the curvature
    # of the interface where a particle holds both
    assert y.min() == pytest.approx(BINODAL[0], abs=3e-3)
    assert y.max() == pytest.approx(BINODAL[1], abs=3e-3)


def test_the_particles_come_to_one_chemical_potential(rested):
    mu = rested[MU].entries[:, :, -1]
    # from one particle to the next, which exchange lithium through the
    # electrolyte, and within each: more slowly in the lithium-poor ones, where
    # the mobility is small
    surface = rested[f"LFP surface {MU.removeprefix('LFP ')}"].entries[:, -1]
    assert np.ptp(surface) < 1e-7
    assert np.ptp(mu) < 1e-5
    # that of the two-phase state, zero, but for the curvature
    assert abs(mu.mean()) < 0.2
    # so the cell rests on the plateau: 3.4 V against lithium, less the
    # potential of the graphite
    T = 298.15
    plateau = rested["Positive intercalation equilibrium potential [V]"].entries
    reference = F * 3.4 / (R * T) - float(
        laws_of.SolvationMixture(4.0).f(1000.0 / 16910.0)
    )
    y_e = rested["Electrolyte occupancy of Li+"].entries[-1, -1]
    expected = (
        R
        * T
        / F
        * (reference + float(laws_of.SolvationMixture(4.0).f(y_e)) - mu.mean())
    )
    np.testing.assert_allclose(plateau[:, -1], expected, rtol=0, atol=1e-7)


def test_the_reaction_takes_the_potential_at_the_surface(built):
    # while the particles separate the potential at the surface is not the
    # mixing function at the occupancy there
    solution = simulation(built, parameter_values()).solve([0, 1800])
    T = 298.15
    mixture = laws_of.SolvationMixture(4.0)
    delta_g = F * 3.4 / (R * T) - float(mixture.f(1000.0 / 16910.0))
    y_e = solution["Electrolyte occupancy of Li+"].entries[
        -POINTS["x_positive_electrode"] :
    ]
    mu = solution[f"LFP surface {MU.removeprefix('LFP ')}"].entries
    U = solution["Positive intercalation equilibrium potential [V]"].entries
    np.testing.assert_allclose(
        U, R * T / F * (delta_g + mixture.f(y_e) - mu), rtol=0, atol=1e-10
    )
    of_occupancy = LATTICE_GAS.f(solution["LFP surface occupancy of Li"].entries)
    assert np.abs(of_occupancy - mu).max() > 0.1


# What is not built ---------------------------------------------------------------


def test_what_is_not_built_says_so():
    # in a phase that is not resolved as spheres
    separating = net.PhaseLaws(
        mixing=net.CahnHilliard(*SEI_LAWS[sei].mixing.species),
        transport=SEI_LAWS[sei].transport,
    )
    with pytest.raises(
        NotImplementedError, match=r"CahnHilliard.*of phase 'SEI' in Shells"
    ):
        with_sei(laws=SEI_LAWS | {sei: separating})
    # in the spheres under a shell
    under = net.PhaseLaws(
        mixing=net.CahnHilliard(Li, lattice),
        transport=[net.LatticeDiffusion(Li), net.Conduction(e), net.Immobile(lattice)],
    )
    with pytest.raises(
        NotImplementedError, match=r"'graphite' with CahnHilliard.*under the shells"
    ):
        with_sei(laws=SEI_LAWS | {coated_graphite: under})
