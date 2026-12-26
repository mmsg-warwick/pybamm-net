"""A cell with a layer on its negative particles, built from its definition:
what is derived, and against the cell that version 0.1.0 assembled by hand,
whose solutions are stored in tests/data/reference.npz (written by
tests/data/generate_reference.py)."""

import numpy as np
import pybamm
import pytest
from test_build_porous_stack import (
    ANODIC,
    LAYERS,
    POINTS,
    REFERENCE,
    Li,
    Li_ion,
    cell,
    constitutive,
    e,
    electrolyte,
    graphite,
    lattice,
    negative_particle,
    nmc,
    pores,
    positive_particle,
    solvent,
    stack,
)
from test_build_porous_stack import parameter_values as without_layer

import pybamm_net as net
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.parameters import lgm50_net_sei

T_END = 900  # [s]
MONTH = 30 * 24 * 3600  # [s]
CYCLE = [
    "Discharge at C/2 for 20 minutes",
    "Rest for 10 minutes",
    "Charge at C/2 for 20 minutes",
]
DAY = (
    "Discharge at C/10 for 3 hours",
    "Rest for 4 hours",
    "Charge at C/10 until 4.2 V",
    "Rest for 14 hours",
)

# The layer: a region, a phase with the species that it is made of, and the
# four reactions on its two faces, which take the place of intercalation
layer = net.Region("SEI")
product = net.Species("SEI product")
sei = net.Phase("SEI", layer, [product, Li_ion, e])

inner_intercalation = net.Reaction(
    "SEI intercalation", graphite[Li] >> sei[Li_ion] + graphite[e]
)
electron_transfer = net.Reaction("electron transfer", sei[e] >> graphite[e])
ion_transfer = net.Reaction("ion transfer", sei[Li_ion] >> electrolyte[Li_ion])
formation = net.Reaction(
    "formation",
    sei[product] >> electrolyte[Li_ion] + electrolyte[solvent] + sei[e],
)
REACTIONS = (
    inner_intercalation,
    electron_transfer,
    ion_transfer,
    formation,
    ANODIC[1],
)
SEI_LAWS = {
    sei: net.PhaseLaws(
        mixing=net.LatticeGas(Li_ion, product),
        transport=[net.TwoCarrierTransport(Li_ion, e), net.Immobile(product)],
    ),
    electron_transfer: net.ReactionLaws(kinetics=net.Equilibrium()),
    formation: net.ReactionLaws(kinetics=net.OneWay(net.ButlerVolmer(), "backward")),
}


def with_sei(reactions=REACTIONS, laws=None, **changes):
    """The cell with the layer."""
    return cell(
        reactions=reactions,
        phases=[graphite, nmc, electrolyte, sei],
        constitutive=constitutive(laws=SEI_LAWS if laws is None else laws),
        representation=stack(shells={layer: negative_particle}, **changes),
    )


def parameter_values(**changes):
    """The parameter set of the cell with the layer, ``LGM50_NET_SEI``, with
    changes."""
    return pybamm.ParameterValues(lgm50_net_sei.get_parameter_values() | changes)


def tight():
    return pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)


def tighter():
    return pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)


def solve(model, values=None, t_end=T_END, points=None, solver=None):
    """On a coarse mesh, unless another is given."""
    simulation = pybamm.Simulation(
        model,
        parameter_values=values or parameter_values(),
        var_pts=(POINTS | {"xi_SEI": 10}) if points is None else points,
        solver=solver or tight(),
    )
    return simulation.solve([0, t_end], t_interp=np.linspace(0, t_end, 7))


def steady(field, **tolerance):
    """Assert that a field along the stack keeps the values it starts with."""
    np.testing.assert_allclose(
        field, np.broadcast_to(field[..., :1], field.shape), **tolerance
    )


@pytest.fixture(scope="module")
def built():
    return with_sei()


@pytest.fixture(scope="module")
def discharge(built):
    """A quarter of an hour at 1C, which is nearly as far as these parameters
    go before the surface of the positive particles fills."""
    return solve(built, solver=tighter())


@pytest.fixture(scope="module")
def storage(built):
    """A month at rest, in which the layer grows from 5 nm to 40 nm."""
    values = parameter_values(**{"Current function [A]": 0.0})
    return solve(built, values, t_end=MONTH, solver=tighter())


# Against the cell assembled by hand ---------------------------------------------

SAME = (
    "Voltage [V]",
    "SEI current density [A.m-2]",
    "SEI thickness [m]",
    "SEI growth rate [m.s-1]",
    "SEI occupancy of Li+",
    "SEI inner-face occupancy of Li+",
    "SEI outer-face occupancy of Li+",
    "SEI reduced potential [V]",
    "SEI electrostatic potential [V]",
    "SEI electrostatic potential at inner face [V]",
    "SEI electrostatic potential at outer face [V]",
    "SEI outer-face specific area [m-1]",
    "SEI intercalation current density [A.m-2]",
    "Electron transfer current density [A.m-2]",
    "Ion transfer current density [A.m-2]",
    "Formation current density [A.m-2]",
    "SEI intercalation overpotential [V]",
    "Ion transfer overpotential [V]",
    "Formation overpotential [V]",
    "Electrolyte volume fraction",
    "Electrolyte concentration of Li+ [mol.m-3]",
    "Electrolyte electrostatic potential [V]",
    "Graphite occupancy of Li",
    "NMC occupancy of Li",
    "Graphite electrostatic potential [V]",
    "Total Li+ in SEI [mol]",
    "Total SEI product in SEI [mol]",
    "Total Li+ in electrolyte [mol]",
)
# what stays far from zero in a month at rest
STORED = (
    "Voltage [V]",
    "SEI thickness [m]",
    "SEI growth rate [m.s-1]",
    "SEI occupancy of Li+",
    "SEI outer-face specific area [m-1]",
    "Formation current density [A.m-2]",
    "Formation overpotential [V]",
    "Electrolyte volume fraction",
    "Electrolyte concentration of Li+ [mol.m-3]",
    "Graphite occupancy of Li",
    "NMC occupancy of Li",
    "Total Li+ in SEI [mol]",
    "Total SEI product in SEI [mol]",
    "Total Li+ in electrolyte [mol]",
)


@pytest.mark.parametrize("name", SAME)
def test_equal_to_the_cell_assembled_by_hand(discharge, name):
    """On a 1C discharge, with a solver a hundred times tighter than
    elsewhere: the two cells are apart by its tolerance. The current in the
    layer is a difference of potentials that are nearly equal, and agrees
    less closely."""
    expected = REFERENCE[f"layer: {name}"]
    scale = np.abs(expected).max()
    tolerance = 1e-5 if name == "SEI current density [A.m-2]" else 1e-7
    np.testing.assert_allclose(
        discharge[name].entries, expected, rtol=tolerance, atol=tolerance * scale
    )


@pytest.mark.parametrize("name", STORED)
def test_storage_is_that_of_the_cell_assembled_by_hand(storage, name):
    expected = REFERENCE[f"storage: {name}"]
    scale = np.abs(expected).max()
    np.testing.assert_allclose(
        storage[name].entries, expected, rtol=1e-6, atol=1e-6 * scale
    )


def test_the_layer_grows_in_storage(storage):
    assert storage.termination == "final time"
    thickness = storage["X-averaged SEI thickness [m]"].entries
    assert thickness[0] == pytest.approx(5e-9)
    assert thickness[-1] == pytest.approx(39.7e-9, rel=1e-2)
    total = total_lithium(storage)
    np.testing.assert_allclose(total, total[0], rtol=1e-9)


# What is derived -----------------------------------------------------------------

LITHIUM = (
    "Total Li in graphite [mol]",
    "Total Li in NMC [mol]",
    "Total Li+ in electrolyte [mol]",
    "Total Li+ in SEI [mol]",
    "Total SEI product in SEI [mol]",
)


def total_lithium(solution):
    return sum(solution[name].entries for name in LITHIUM)


def test_lithium_is_conserved(discharge):
    """Each unit of the product binds one lithium: with what moves in the
    three phases and in the layer, the total stays."""
    total = total_lithium(discharge)
    np.testing.assert_allclose(total, total[0], rtol=1e-11)
    made = discharge["Total SEI product in SEI [mol]"].entries
    assert made[-1] > made[0]


def test_the_pores_lose_the_volume_that_the_layer_gains(discharge):
    electrode = slice(0, POINTS["x_negative_electrode"])
    pores_ = discharge["Electrolyte volume fraction"].entries
    layers = discharge["SEI volume fraction"].entries
    steady(pores_[electrode] + layers, rtol=1e-13)
    assert np.all(layers[:, -1] > layers[:, 0])
    # where there is no layer the pores keep their volume, and so do the
    # particles everywhere
    steady(pores_[electrode.stop :], rtol=0)
    steady(discharge["Graphite volume fraction"].entries, rtol=0)


def test_the_layer_grows_by_the_molar_volume_of_what_is_made(discharge):
    """Formation is written as the product dissolving, and runs backwards:
    each mole that it makes adds the molar volume to the layer."""
    volume = parameter_values()["Molar volume of SEI product in SEI [m3.mol-1]"]
    rate = discharge["Formation rate [mol.m-2.s-1]"].entries
    assert rate.min() < 0
    # the switch is smooth: what it lets through the wrong way is negligible
    assert rate.max() < 1e-3 * -rate.min()
    np.testing.assert_allclose(
        discharge["SEI growth rate [m.s-1]"].entries, -volume * rate, rtol=1e-12
    )
    # filling the sites of the layer does not thicken it
    filled = discharge["Total Li+ in SEI [mol]"].entries
    assert np.ptp(filled) > 0.1 * filled[0]


def test_electron_transfer_stays_at_equilibrium(discharge):
    """It gives the potential of the layer on its inner face, and carries the
    current that intercalation does not: what leaves the outer face."""
    across = (
        discharge["Graphite electrostatic potential [V]"].entries
        - discharge["SEI electrostatic potential at inner face [V]"].entries
    )
    np.testing.assert_allclose(
        across, discharge["Electron transfer equilibrium potential [V]"].entries
    )
    inner = (
        discharge["SEI intercalation current density [A.m-2]"].entries
        + discharge["Electron transfer current density [A.m-2]"].entries
    )
    outer = (
        discharge["Ion transfer current density [A.m-2]"].entries
        + discharge["Formation current density [A.m-2]"].entries
    )
    radius = parameter_values()["Negative particle radius [m]"]
    ratio = (1 + discharge["SEI thickness [m]"].entries / radius) ** 2
    np.testing.assert_allclose(inner, ratio * outer, rtol=1e-10)
    np.testing.assert_allclose(
        discharge["Interfacial current density [A.m-2]"].entries[
            : POINTS["x_negative_electrode"]
        ],
        inner,
        rtol=1e-12,
    )


def test_rest_starts_at_the_equilibrium_of_the_reactions_that_run_both_ways(built):
    """The initial potentials are those with electron transfer, ion transfer
    and positive intercalation at rest. Formation runs one way and gives no
    potential: in the initial state of the parameter set it is 6 RT/F from rest. With
    formation too slow to disturb the others, the cell starts there."""
    slow = {
        "Current function [A]": 0.0,
        "Formation exchange-current density [A.m-2]": 1e-30,
    }
    rest = solve(built, parameter_values(**slow), t_end=60)
    for reaction in ("Ion transfer", "Positive intercalation", "SEI intercalation"):
        overpotential = rest[f"{reaction} overpotential [V]"].entries
        np.testing.assert_allclose(overpotential, 0, atol=1e-9)
    thermal = R * 298.15 / F
    np.testing.assert_allclose(
        rest["Formation overpotential [V]"].entries, -6 * thermal, atol=1e-9
    )
    steady(rest["Voltage [V]"].entries, atol=1e-9)


@pytest.fixture(scope="module")
def cycle(built):
    """Discharge, rest and charge, driven by an experiment, on the default
    mesh."""
    experiment = pybamm.Experiment(CYCLE, period="2 minutes")
    simulation = pybamm.Simulation(
        built,
        parameter_values=parameter_values(),
        experiment=experiment,
        solver=tight(),
    )
    return simulation.solve()


def test_formation_runs_one_way(discharge, cycle):
    for solution in (discharge, cycle):
        j_form = solution["Formation current density [A.m-2]"].entries
        # the switch is smooth: what it lets through the wrong way is negligible
        assert j_form.max() < 1e-3 * -j_form.min()
        thickness = solution["X-averaged SEI thickness [m]"].entries
        assert np.all(np.diff(thickness) > -1e-6 * np.ptp(thickness))


def test_one_way_refers_to_the_equation_as_written(discharge):
    """Formation turned round and let run forwards is the same reaction."""
    turned = net.Reaction(
        "formation",
        electrolyte[Li_ion] + electrolyte[solvent] + sei[e] >> sei[product],
    )
    forward = net.ReactionLaws(kinetics=net.OneWay(net.ButlerVolmer(), "forward"))
    reactions = (*REACTIONS[:3], turned, REACTIONS[4])
    laws = {key: law for key, law in SEI_LAWS.items() if key != formation}
    gibbs = "Formation dimensionless reaction Gibbs energy [-]"
    values = parameter_values()
    values[gibbs] = -values[gibbs]
    solution = solve(
        with_sei(reactions, laws | {turned: forward}), values, solver=tighter()
    )
    np.testing.assert_allclose(
        solution["SEI thickness [m]"].entries,
        discharge["SEI thickness [m]"].entries,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        solution["Formation current density [A.m-2]"].entries,
        -discharge["Formation current density [A.m-2]"].entries,
        rtol=1e-6,
        atol=1e-12,
    )


def test_pore_closure_stops_the_solve(built):
    """The balance of the pores divides by their volume fraction, so a solve
    stops a margin before a layer fills them."""
    narrow = {"Current function [A]": 0.0, "Negative electrode porosity": 0.002}
    solution = solve(built, parameter_values(**narrow), t_end=MONTH)
    assert solution.termination == (
        "event: Minimum electrolyte volume fraction in the negative electrode"
    )
    left = solution["Electrolyte volume fraction"].entries[:, -1].min()
    assert left == pytest.approx(1e-3, abs=1e-6)


# A layer that does not grow -----------------------------------------------------


@pytest.fixture(scope="module")
def passive():
    """A layer that lithium ions cross and nothing else: no electrons enter
    it, and nothing makes its product. No reaction stays at equilibrium on its
    inner face, so its potential there is solved for."""
    reactions = (inner_intercalation, ion_transfer, ANODIC[1])
    model = with_sei(reactions, {sei: SEI_LAWS[sei]})
    values = parameter_values()
    for name in ("Electron transfer", "Formation"):
        del values[f"{name} dimensionless reaction Gibbs energy [-]"]
    # a layer that lithium ions cross easily
    values["Charge mobility in SEI [m2.V-1.s-1]"] = 1e-3 / F
    values["SEI reference diffusivity [m2.s-1]"] = 1e-12
    values["Ion transfer exchange-current density [A.m-2]"] = 1e3
    return model, solve(model, values, t_end=600)


def test_a_layer_without_formation_keeps_its_thickness(passive):
    model, solution = passive
    assert solution.termination == "final time"
    np.testing.assert_allclose(solution["SEI thickness [m]"].entries, 5e-9, rtol=1e-12)
    np.testing.assert_array_equal(solution["SEI growth rate [m.s-1]"].entries, 0)
    assert "Molar volume of SEI product in SEI [m3.mol-1]" not in (
        model.parameter_descriptions
    )
    assert not [event for event in model.events if "volume fraction" in event.name]
    steady(solution["Electrolyte volume fraction"].entries, rtol=1e-12)


def test_a_layer_without_formation_conserves_lithium_and_charge(passive):
    _, solution = passive
    total = sum(solution[name].entries for name in LITHIUM[:4])
    np.testing.assert_allclose(total, total[0], rtol=1e-11)
    # the layer stores no charge: what enters through its inner face leaves
    # through its outer one
    radius = parameter_values()["Negative particle radius [m]"]
    ratio = (1 + 5e-9 / radius) ** 2
    np.testing.assert_allclose(
        solution["SEI intercalation current density [A.m-2]"].entries[:, 1:],
        ratio * solution["Ion transfer current density [A.m-2]"].entries[:, 1:],
        rtol=1e-6,
    )
    assert np.all(solution["SEI intercalation current density [A.m-2]"].entries > 0)


def test_a_thin_layer_that_conducts_well_leaves_the_cell_as_it_was(passive):
    """Against the cell without the layer. With ion transfer fast, the two
    reactions in series are intercalation: their Gibbs energies add up to
    its own."""
    _, solution = passive
    without = solve(cell(), without_layer(), t_end=600, points=POINTS)
    difference = solution["Voltage [V]"].entries - without["Voltage [V]"].entries
    assert 0 < np.abs(difference[1:]).max() < 1e-3


# A month of daily use -------------------------------------------------------------


@pytest.mark.slow
def test_a_month_of_daily_use_conserves_lithium(built):
    """Thirty days of a discharge, a rest, a charge and a rest. The lithium
    that the layer binds is the lithium that the rest of the cell loses."""
    experiment = pybamm.Experiment([DAY] * 30, period="30 minutes")
    simulation = pybamm.Simulation(
        built,
        parameter_values=parameter_values(),
        experiment=experiment,
        solver=tight(),
    )
    month = simulation.solve()
    assert month.termination == "final time"
    assert len(month.cycles) == 30
    total = total_lithium(month)
    np.testing.assert_allclose(total, total[0], rtol=1e-8)
    bound = month["Total SEI product in SEI [mol]"].entries
    rest = total - bound
    assert bound[-1] - bound[0] == pytest.approx(rest[0] - rest[-1], rel=1e-6)
    assert bound[-1] > 2 * bound[0]
    thickness = month["X-averaged SEI thickness [m]"].entries
    assert np.all(np.diff(thickness) > -1e-6 * np.ptp(thickness))


# Parameters and what a model says of itself --------------------------------------


def test_every_parameter_is_described(built):
    used = {parameter.name for parameter in built.parameters}
    geometry = {
        "Negative electrode thickness [m]",
        "Separator thickness [m]",
        "Positive electrode thickness [m]",
        "Negative particle radius [m]",
        "Positive particle radius [m]",
    }
    assert used | geometry == set(built.parameter_descriptions)
    assert set(built.parameter_descriptions) == set(parameter_values().keys())


def test_parameters_of_the_layer(built):
    described = built.parameter_descriptions
    added = set(parameter_values().keys()) - set(without_layer().keys())
    assert len(added) == 18
    assert added <= set(described)
    volume = described["Molar volume of SEI product in SEI [m3.mol-1]"]
    assert "Volume of SEI per mole of SEI product" in volume
    assert (
        "with SEI at its initial thickness" in described["Negative electrode porosity"]
    )
    assert "with SEI" not in described["Positive electrode porosity"]
    gibbs = described["Formation dimensionless reaction Gibbs energy [-]"]
    assert "SEI product|SEI >> Li+|electrolyte + solvent|electrolyte + e-|SEI" in gibbs
    # an equilibrium has a Gibbs energy and no rate
    assert "Electron transfer dimensionless reaction Gibbs energy [-]" in described
    assert "Electron transfer exchange-current density [A.m-2]" not in described


def test_model_says_where_each_reaction_takes_place(built):
    """Deduced from the phases of the reaction and from what the
    representation puts in contact."""
    assert built.placements == {
        inner_intercalation: "on the inner face of SEI",
        electron_transfer: "on the inner face of SEI",
        ion_transfer: "on the outer face of SEI",
        formation: "on the outer face of SEI",
        ANODIC[1]: "on the surface of positive particle",
    }
    text = str(built)
    assert "Where the reactions take place" in text
    assert "formation: on the outer face of SEI" in text
    assert "positive intercalation: on the surface of positive particle" in text


def test_model_prints_its_shell(built):
    assert "SEI: a shell on negative particle" in str(built)
    assert "xi_SEI" in built.default_var_pts
    assert "negative particle SEI" in built.default_geometry


def test_mixing_laws_say_which_species_carry_volume():
    assert net.LatticeGas(Li_ion, product).carries_volume == (product,)
    assert net.MeasuredMixing(Li, lattice).carries_volume == (lattice,)
    assert net.RedlichKister(Li, lattice).carries_volume == (lattice,)
    anion = electrolyte.species[2]
    assert net.SolvationMixture(solvent, Li_ion, anion).carries_volume == (
        solvent,
        Li_ion,
        anion,
    )


# What is refused -----------------------------------------------------------------


def test_particles_under_a_shell_do_not_meet_the_pores():
    with pytest.raises(ValueError, match="do not meet: 'SEI' is between them"):
        with_sei((*REACTIONS, ANODIC[0]))


def test_a_reaction_needs_phases_that_are_in_contact():
    """The two electrodes are in different layers, and the layer on the
    negative particles does not reach the positive ones."""
    shuttle = net.Reaction("shuttle", graphite[Li] + nmc[e] >> nmc[Li] + graphite[e])
    with pytest.raises(ValueError, match="'graphite' and 'NMC', which do not meet"):
        with_sei((*REACTIONS, shuttle))
    with pytest.raises(ValueError, match="'graphite' and 'NMC', which do not meet"):
        cell(reactions=(*ANODIC, shuttle))
    across = net.Reaction("across", sei[e] >> nmc[e])
    with pytest.raises(ValueError, match="'SEI' and 'NMC', which do not meet"):
        with_sei((*REACTIONS, across))
    # in a bulk, or where three phases meet
    anion = electrolyte.species[2]
    bulk = net.Reaction(
        "pairing", electrolyte[Li_ion] + electrolyte[anion] >> electrolyte[solvent]
    )
    with pytest.raises(NotImplementedError, match="not between two phases"):
        with_sei((*REACTIONS, bulk))
    triple = net.Reaction(
        "triple", graphite[Li] + sei[e] >> electrolyte[Li_ion] + 2 * graphite[e]
    )
    with pytest.raises(NotImplementedError, match="'graphite', 'SEI', 'electrolyte'"):
        with_sei((*REACTIONS, triple))


def test_what_is_not_built_says_so():
    at_rest = net.ReactionLaws(kinetics=net.Equilibrium())
    # two reactions at equilibrium on the same face
    with pytest.raises(NotImplementedError, match="'SEI intercalation' at equilib"):
        with_sei(laws=SEI_LAWS | {inner_intercalation: at_rest})
    # at equilibrium on the outer face
    with pytest.raises(NotImplementedError, match="'ion transfer' at equilibrium"):
        with_sei(laws=SEI_LAWS | {ion_transfer: at_rest})
    # the product made where the layer meets the particle
    under = net.Reaction("growth from below", sei[product] >> graphite[Li])
    with pytest.raises(NotImplementedError, match="does not move charge"):
        with_sei((*REACTIONS, under))
    charged = net.Reaction(
        "growth from below", sei[product] + sei[e] >> graphite[Li] + graphite[e]
    )
    with pytest.raises(NotImplementedError, match="on the inner face of its shell"):
        with_sei((*REACTIONS, charged))
    # a lattice that a reaction uses up
    corrosion = net.Reaction("corrosion", graphite[lattice] >> sei[Li_ion])
    with pytest.raises(
        NotImplementedError, match=r"lattice\|graphite, which has no balance"
    ):
        with_sei((*REACTIONS, corrosion))
    # a shell that is not a mixed conductor on a lattice
    diffusing = net.PhaseLaws(
        mixing=net.LatticeGas(Li_ion, product),
        transport=[
            net.LatticeDiffusion(Li_ion),
            net.Conduction(e),
            net.Immobile(product),
        ],
    )
    with pytest.raises(NotImplementedError, match="in a shell, which is not TwoCarr"):
        with_sei(laws=SEI_LAWS | {sei: diffusing})


@pytest.mark.parametrize(
    ("shells", "error", "message"),
    [
        ({"SEI": negative_particle}, TypeError, "needs Regions"),
        ({layer: pores}, ValueError, "not one of the regions of spheres"),
        ({layer: "negative particle"}, ValueError, "not one of the regions of spheres"),
        ({pores: negative_particle}, ValueError, "a shell and something else"),
        (
            {positive_particle: negative_particle},
            ValueError,
            "a shell and something else",
        ),
        (
            {layer: negative_particle, net.Region("film"): negative_particle},
            ValueError,
            "more than one shell",
        ),
    ],
)
def test_shells_of_a_stack_are_checked(shells, error, message):
    with pytest.raises(error, match=message):
        stack(shells=shells)


def test_stack_says_where_its_shells_are():
    with_shell = stack(shells={layer: negative_particle})
    assert with_shell.shell_on(negative_particle) == layer
    assert with_shell.shell_on(positive_particle) is None
    assert stack().shells == {}
    assert LAYERS[0] in str(with_shell)
