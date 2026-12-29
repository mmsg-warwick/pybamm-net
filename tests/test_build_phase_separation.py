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


# The parameter set ---------------------------------------------------------------


def test_the_parameter_set_is_registered_and_complete(built):
    from pybamm_net.parameters import lfp_like_net

    values = pybamm.ParameterValues(net.parameter_sets["LFP_like_NET"]())
    assert dict(values) == dict(
        pybamm.ParameterValues(lfp_like_net.get_parameter_values())
    )
    # every parameter of the model has a value, and the set has no other
    assert set(values.keys()) == set(built.parameter_descriptions)
    # nothing of the positive electrode of the cell that it starts from is left
    assert not [name for name in values if "NMC" in name]
    # a gap, and an interface that the default mesh of a particle resolves
    mixing = laws_of.LatticeGas(values["LFP lattice-gas interaction parameter [-]"])
    assert mixing.beta < laws_of.LatticeGas.BETA_CRITICAL
    width = laws_of.GradientEnergy(
        mixing, values["LFP gradient length [m]"]
    ).interface_width()
    cells = width / (values["LFP particle radius [m]"] / 40)
    assert cells == pytest.approx(2.49, abs=0.01)
    # the positive electrode holds the nominal capacity and is the smaller
    area = values["Electrode width [m]"] * values["Electrode height [m]"]

    def capacity(layer, phase):
        return (
            values[f"{layer} electrode thickness [m]"]
            * values[f"{layer} electrode active material volume fraction"]
            * values[f"Maximum concentration in {phase} [mol.m-3]"]
            * area
            * F
            / 3600
        )

    assert capacity("Positive", "LFP") == pytest.approx(4.0, rel=0.03)
    assert capacity("Negative", "graphite") > capacity("Positive", "LFP")
    # and it is all that the model asks for
    simulation(built, values).build()


def test_a_rest_is_within_the_spinodal_potentials_of_the_parameter_set(built):
    from pybamm_net.parameters import lfp_like_net

    values = pybamm.ParameterValues(lfp_like_net.get_parameter_values())
    experiment = pybamm.Experiment(
        ["Discharge at C/5 for 2 hours", "Rest for 200 hours"]
    )
    solution = simulation(built, values, experiment=experiment).solve()
    # At rest the positive electrode is at the potential of its two-phase
    # state against lithium in the reference electrolyte, shifted by the
    # chemical potential that its particles share and by the concentration of
    # the electrolyte. That potential is not zero: particles that are each in
    # one phase can rest anywhere between the two spinodal potentials, 37 mV
    # either side.
    T = values["Reference temperature [K]"]
    mixture = laws_of.SolvationMixture(values["Electrolyte solvation number [-]"])
    c_max = values["Maximum concentration in electrolyte [mol.m-3]"]
    y_e = solution["Electrolyte occupancy of Li+"].entries[-1, -1]
    shift = (
        R
        * T
        / F
        * float(
            mixture.f(y_e) - mixture.f(lfp_like_net.REFERENCE_CONCENTRATION / c_max)
        )
    )
    U = solution["Positive intercalation equilibrium potential [V]"].entries[:, -1]
    mu = solution[f"LFP surface {MU.removeprefix('LFP ')}"].entries[:, -1]
    assert np.ptp(U) < 1e-7
    assert np.ptp(mu) < 1e-6
    assert abs(mu.mean()) < LATTICE_GAS.f(SPINODAL[0])
    assert U.mean() - shift == pytest.approx(
        lfp_like_net.TWO_PHASE_POTENTIAL - R * T / F * mu.mean(), abs=1e-7
    )
    total = sum(solution[name].entries for name in LITHIUM)
    np.testing.assert_allclose(total, total[0], rtol=1e-12)


# A cycle of the LFP-like cell ----------------------------------------------------

CYCLE = [
    "Discharge at C/20 until 3.0 V",
    "Rest for 1 hour",
    "Charge at C/20 until 3.5 V",
]


def run(steps, radial_points=None, **changes):
    """Run an experiment on the LFP-like cell, with eight groups of particles
    across each electrode unless ``changes`` has other points or values."""
    from pybamm_net.parameters import lfp_like_net

    values = pybamm.ParameterValues(lfp_like_net.get_parameter_values())
    points = {name: n for name, n in changes.items() if name.startswith("x_")}
    values.update({name: v for name, v in changes.items() if name not in points})
    model = cell()
    made = simulation(model, values, radial_points, pybamm.Experiment(steps))
    made.var_pts.update(points)
    return made.solve()


def overshoot():
    """How far from the potential of its two-phase state a uniform particle
    is when it reaches the spinodal [V]: 37 mV."""
    return R * 298.15 / F * float(LATTICE_GAS.f(SPINODAL[0]))


def electrode_potential(step):
    """Potential of the positive electrode against lithium in the reference
    electrolyte [V], less that of its two-phase state, averaged across the
    electrode, and the fraction of the step that has passed, by charge."""
    from pybamm_net.parameters import lfp_like_net

    T = 298.15
    mixture = laws_of.SolvationMixture(4.0)
    eta = step["Positive intercalation overpotential [V]"].entries
    against_electrolyte = (
        step["Positive intercalation equilibrium potential [V]"].entries + eta
    )
    y_e = step["Electrolyte occupancy of Li+"].entries[-eta.shape[0] :]
    y_ref = lfp_like_net.REFERENCE_CONCENTRATION / 16910.0
    potential = against_electrolyte - R * T / F * (mixture.f(y_e) - mixture.f(y_ref))
    charge = step["Discharge capacity [A.h]"].entries
    return (
        potential.mean(axis=0) - lfp_like_net.TWO_PHASE_POTENTIAL,
        (charge - charge[0]) / (charge[-1] - charge[0]),
    )


def plateau(step):
    """The potential of the positive electrode from 20 to 80 % of a step, at
    equal intervals of charge: the solver chooses its own times, which differ
    from one machine to another, and a mean over them is not a mean over the
    step."""
    potential, passed = electrode_potential(step)
    return np.interp(np.linspace(0.2, 0.8, 601), passed, potential)


def filling(step):
    """Mean occupancy of the particles at each point of the positive
    electrode, in time."""
    y = step["LFP occupancy of Li"].entries
    weights = np.diff(np.linspace(0, 1, y.shape[0] + 1) ** 3)
    return np.tensordot(weights, y, axes=(0, 0))


@pytest.fixture(scope="module")
def cycle():
    """A discharge, a rest and a charge at C/20."""
    return run(CYCLE)


@pytest.fixture(scope="module")
def one_phase():
    """The same cycle of the same cell with an ideal lattice in the positive
    electrode, which does not separate."""
    return run(CYCLE, **{"LFP lattice-gas interaction parameter [-]": 0.0})


def test_the_cycle_runs_to_its_cut_offs(cycle):
    assert [step.termination for step in cycle.cycles] == [
        "event: Voltage < 3.0 [V] [experiment]",
        "final time",
        "event: Voltage > 3.5 [V] [experiment]",
    ]
    discharged = cycle.cycles[0]["Discharge capacity [A.h]"].entries[-1]
    assert discharged == pytest.approx(4.06, abs=0.02)
    # the charge gives it back
    assert cycle["Discharge capacity [A.h]"].entries[-1] == pytest.approx(0, abs=0.03)


def test_lithium_is_conserved_through_the_cycle(cycle):
    total = sum(cycle[name].entries for name in LITHIUM)
    np.testing.assert_allclose(total, total[0], rtol=1e-12)
    # and the particles of the positive electrode take the charge that passes
    from pybamm_net.parameters import lfp_like_net

    values = lfp_like_net.get_parameter_values()
    capacity = (
        values["Maximum concentration in LFP [mol.m-3]"]
        * values["Positive electrode active material volume fraction"]
        * values["Positive electrode thickness [m]"]
        * values["Electrode width [m]"]
        * values["Electrode height [m]"]
        * F
        / 3600
    )
    discharge = cycle.cycles[0]
    y = filling(discharge).mean(axis=0)
    charge = discharge["Discharge capacity [A.h]"].entries
    np.testing.assert_allclose((y - y[0]) * capacity, charge, atol=1e-8)


def test_the_plateaus_are_between_the_spinodal_and_the_two_phase_state(cycle):
    # The cell does not sit at the potential of its two-phase state. Particles
    # separate only at the spinodal, a group at a time: the potential falls to
    # that of the spinodal, 37 mV below, and recovers to that of the
    # two-phase state when a group has separated.
    discharge = plateau(cycle.cycles[0])
    assert discharge.min() == pytest.approx(-overshoot(), abs=3e-3)
    assert -1e-3 < discharge.max() < 0
    assert -0.5 * overshoot() < discharge.mean() < -0.25 * overshoot()
    # the charge mirrors it
    charge = plateau(cycle.cycles[2])
    assert charge.max() == pytest.approx(overshoot(), abs=3e-3)
    assert 0 < charge.min() < 1e-3
    assert charge.mean() == pytest.approx(-discharge.mean(), abs=1e-3)


def test_charge_and_discharge_differ(cycle, one_phase):
    def gap(solution):
        return plateau(solution.cycles[2]).mean() - plateau(solution.cycles[0]).mean()

    # at C/20 the two are apart by three quarters of the overshoot of one
    # spinodal, 27 mV
    assert 0.6 * overshoot() < gap(cycle) < 2 * overshoot()
    # which is not resistance: without the gap in the free energy the two are
    # within 5 mV (0.6 mV)
    assert abs(gap(one_phase)) < 5e-3


def test_a_cell_of_one_phase_has_no_plateau(cycle, one_phase):
    def fall(solution):
        """Fall of the potential from 20 to 80 % of the discharge [V], along
        the line fitted to it: the teeth of the plateau average out."""
        potential, passed = electrode_potential(solution.cycles[0])
        window = np.linspace(0.2, 0.8, 601)
        slope, _ = np.polyfit(window, np.interp(window, passed, potential), 1)
        return -0.6 * slope

    # an ideal lattice falls by about (R T / F) [f(0.8) - f(0.2)] = 71 mV
    assert fall(one_phase) == pytest.approx(R * 298.15 / F * 2 * np.log(4), rel=0.1)
    # with the gap it has no trend
    assert abs(fall(cycle)) < 0.25 * fall(one_phase)


def test_the_particles_separate_a_few_groups_at_a_time(cycle):
    discharge = cycle.cycles[0]
    _, passed = electrode_potential(discharge)
    y = filling(discharge)
    for fraction in (0.3, 0.5, 0.7):
        at = y[:, np.argmin(np.abs(passed - fraction))]
        rich, waiting = at > 0.9, at < SPINODAL[0] + 0.01
        # every group but two, which are separating, is lithium-rich or waits
        assert rich.sum() + waiting.sum() >= len(at) - 2
        assert rich.sum() == pytest.approx(fraction * len(at), abs=2)
        # those that wait are past the binodal: metastable
        assert at[waiting].min() > BINODAL[0]
        # and the electrode fills from both of its ends
        assert rich[0]
        assert rich[-1]
        assert not rich[len(at) // 2]


@pytest.mark.slow
def test_the_teeth_of_the_plateau_come_from_the_groups_of_particles(cycle):
    # between two groups the potential recovers from the spinodal: by 38 mV
    # with eight groups of particles across the electrode, by 32 mV with
    # sixteen. The teeth are of the mesh along the electrode, not of the model.
    def teeth(solution):
        return np.ptp(plateau(solution.cycles[0]))

    finer = run(CYCLE[:1], x_positive_electrode=16)
    assert teeth(cycle) > 0.035
    assert teeth(finer) < 0.9 * teeth(cycle)


@pytest.mark.slow
def test_forty_points_along_the_radius_are_enough(cycle):
    # 2.5 cells across the interface; with five the plateau is the same
    finer = run(CYCLE[:1], radial_points=80)
    window = np.linspace(0.2, 0.8, 601)
    coarse, fine = (
        np.interp(window, *electrode_potential(solution.cycles[0])[::-1])
        for solution in (cycle, finer)
    )
    assert abs(coarse.mean() - fine.mean()) < 5e-4
    assert abs(coarse.min() - fine.min()) < 5e-4
