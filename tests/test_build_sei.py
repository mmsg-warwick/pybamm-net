"""A cell with a layer on its negative particles, built from its definition:
what is derived, and against the cell that version 0.1.0 assembled by hand,
whose solutions are stored in tests/data/reference.npz (written by
tests/data/generate_reference.py)."""

import numpy as np
import pybamm
import pytest
from test_build_porous_stack import (
    ANODIC,
    GEOMETRY,
    POINTS,
    POSITIVE,
    REFERENCE,
    SEPARATOR,
    Li,
    Li_ion,
    as_in_v0_1_0,
    cell,
    constitutive,
    e,
    electrolyte,
    graphite,
    lattice,
    multiscale,
    nmc,
    solvent,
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

# The layer: a phase with the species that it is made of, and the four
# reactions on its two faces, which take the place of intercalation
product = net.Species("SEI product")
sei = net.Phase("SEI", [product, Li_ion, e])

inner_intercalation = net.Reaction(
    "SEI intercalation", graphite[Li] >> sei[Li_ion] + graphite[e]
)
electron_transfer = net.Reaction("electron transfer", sei[e] >> graphite[e])
ion_transfer = net.Reaction("ion transfer", sei[Li_ion] >> electrolyte[Li_ion])
formation = net.Reaction(
    "formation",
    electrolyte[Li_ion] + electrolyte[solvent] + sei[e] >> sei[product],
)
# The layer is a third phase of the negative electrode, between the other two
COATED = net.PorousLayer(
    "negative electrode",
    [graphite, sei, electrolyte],
    interfaces=[(graphite, sei), (sei, electrolyte)],
)
SEI_GEOMETRY = net.Stack(COATED, SEPARATOR, POSITIVE)
SHELLS = {sei: net.Shells(micro=[Li_ion, e])}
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
    formation: net.ReactionLaws(kinetics=net.ForwardOnly(net.ButlerVolmer())),
}


def with_sei(reactions=REACTIONS, laws=None, **changes):
    """The cell with the layer."""
    return cell(
        reactions=reactions,
        constitutive=constitutive(laws=SEI_LAWS if laws is None else laws),
        **({"geometry": SEI_GEOMETRY, "representation": multiscale(SHELLS)} | changes),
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
def stored(built):
    """The discharge whose solution is stored, with the law of version 0.1.0."""
    return solve(built, parameter_values(**as_in_v0_1_0()), solver=tighter())


@pytest.fixture(scope="module")
def storage(built):
    """A month at rest, in which the layer grows from 5 nm to 40 nm."""
    values = parameter_values(**{"Current function [A]": 0.0} | as_in_v0_1_0())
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


def as_written(name: str) -> int:
    """The cell assembled by hand had formation written as the product
    dissolving. Here it is written the way it runs, so its current and its
    overpotential have the other sign."""
    return -1 if name.startswith("Formation") else 1


@pytest.mark.parametrize("name", SAME)
def test_equal_to_the_cell_assembled_by_hand(stored, name):
    """On a 1C discharge, with a solver a hundred times tighter than
    elsewhere: the two cells are apart by its tolerance. The current in the
    layer is a difference of potentials that are nearly equal, and agrees
    less closely."""
    expected = as_written(name) * REFERENCE[f"layer: {name}"]
    scale = np.abs(expected).max()
    tolerance = 1e-5 if name == "SEI current density [A.m-2]" else 1e-7
    np.testing.assert_allclose(
        stored[name].entries, expected, rtol=tolerance, atol=tolerance * scale
    )


@pytest.mark.parametrize("name", STORED)
def test_storage_is_that_of_the_cell_assembled_by_hand(storage, name):
    expected = as_written(name) * REFERENCE[f"storage: {name}"]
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
    """Formation is written the way it runs: each mole that it makes adds
    the molar volume to the layer."""
    volume = parameter_values()["Molar volume of SEI product in SEI [m3.mol-1]"]
    rate = discharge["Formation rate [mol.m-2.s-1]"].entries
    assert rate.max() > 0
    # the switch is smooth: what it lets through the wrong way is negligible
    assert -rate.min() < 1e-3 * rate.max()
    np.testing.assert_allclose(
        discharge["SEI growth rate [m.s-1]"].entries, volume * rate, rtol=1e-12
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
    # the current of a reaction is counted in the direction it is written
    # in: ion transfer takes positive charge out of the layer, formation
    # brings it in
    outer = (
        discharge["Ion transfer current density [A.m-2]"].entries
        - discharge["Formation current density [A.m-2]"].entries
    )
    radius = parameter_values()["Graphite particle radius [m]"]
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
        rest["Formation overpotential [V]"].entries, 6 * thermal, atol=1e-9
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
        assert -j_form.min() < 1e-3 * j_form.max()
        thickness = solution["X-averaged SEI thickness [m]"].entries
        assert np.all(np.diff(thickness) > -1e-6 * np.ptp(thickness))


def test_forward_only_refers_to_the_equation_as_written():
    """Formation written as the product dissolving, and let run forwards
    only, is another reaction: the layer may dissolve and cannot grow."""
    turned = net.Reaction(
        "formation",
        sei[product] >> electrolyte[Li_ion] + electrolyte[solvent] + sei[e],
    )
    reactions = (*REACTIONS[:3], turned, REACTIONS[4])
    laws = {key: law for key, law in SEI_LAWS.items() if key != formation}
    laws[turned] = SEI_LAWS[formation]
    gibbs = "Formation dimensionless reaction Gibbs energy [-]"
    values = parameter_values()
    values[gibbs] = -values[gibbs]
    solution = solve(with_sei(reactions, laws), values)
    thickness = solution["X-averaged SEI thickness [m]"].entries
    assert np.all(np.diff(thickness) <= 1e-9 * thickness[0])
    assert solution["Formation current density [A.m-2]"].entries.max() < 1e-9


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
    radius = parameter_values()["Graphite particle radius [m]"]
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
        "Graphite particle radius [m]",
        "NMC particle radius [m]",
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
    assert "Li+|electrolyte + solvent|electrolyte + e-|SEI >> SEI product|SEI" in gibbs
    # an equilibrium has a Gibbs energy and no rate
    assert "Electron transfer dimensionless reaction Gibbs energy [-]" in described
    assert "Electron transfer exchange-current density [A.m-2]" not in described


def test_model_says_where_each_reaction_takes_place(built):
    """On the interface of its phases: a face of the layer is known by what
    is on its other side."""
    inner = "where SEI meets graphite: the inner face of its shells"
    outer = "where SEI meets electrolyte: the outer face of its shells"
    assert built.placements == {
        inner_intercalation: inner,
        electron_transfer: inner,
        ion_transfer: outer,
        formation: outer,
        ANODIC[1]: "where NMC meets electrolyte: the surface of its spheres",
    }
    text = str(built)
    assert "Where the reactions take place" in text
    assert f"formation: {outer}" in text


def test_model_prints_its_interfaces_and_its_shells(built):
    text = str(built)
    assert "negative electrode: porous, of graphite, SEI, electrolyte" in text
    assert (
        "graphite | SEI, in the negative electrode\n"
        "    SEI intercalation, electron transfer\n"
        "SEI | electrolyte, in the negative electrode\n"
        "    ion transfer, formation"
    ) in text
    assert "SEI: Shells(micro: Li+, e-), on the spheres of graphite" in text
    assert "xi_SEI" in built.default_var_pts
    assert "graphite particle SEI" in built.default_geometry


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


def test_particles_under_a_shell_do_not_meet_the_medium():
    with pytest.raises(
        ValueError, match="'graphite' and 'electrolyte', which have no interface"
    ) as error:
        with_sei((*REACTIONS, ANODIC[0]))
    assert "with that pair among its interfaces" in str(error.value)


def test_a_reaction_needs_phases_that_meet():
    """It takes place on the interface of its phases, so a definition
    without that interface is refused, whatever the representation."""
    shuttle = net.Reaction("shuttle", graphite[Li] + nmc[e] >> nmc[Li] + graphite[e])
    apart = "'graphite' and 'NMC', which have no interface"
    with pytest.raises(ValueError, match=apart):
        with_sei((*REACTIONS, shuttle))
    with pytest.raises(ValueError, match=apart):
        cell(reactions=(*ANODIC, shuttle))
    with pytest.raises(ValueError, match=apart):
        net.Definition(SEI_GEOMETRY, (*REACTIONS, shuttle), constitutive(laws=SEI_LAWS))
    across = net.Reaction("across", sei[e] >> nmc[e])
    with pytest.raises(ValueError, match="'SEI' and 'NMC', which have no interface"):
        with_sei((*REACTIONS, across))
    # three phases need an interface of each pair
    triple = net.Reaction(
        "triple", graphite[Li] + sei[e] >> electrolyte[Li_ion] + 2 * graphite[e]
    )
    with pytest.raises(ValueError, match="'graphite' and 'electrolyte', which have"):
        with_sei((*REACTIONS, triple))
    # a reaction within one phase needs none, and is not built
    anion = electrolyte.species[2]
    bulk = net.Reaction(
        "pairing", electrolyte[Li_ion] + electrolyte[anion] >> electrolyte[solvent]
    )
    with pytest.raises(NotImplementedError, match="not between two phases"):
        with_sei((*REACTIONS, bulk))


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
    with pytest.raises(
        NotImplementedError, match=r"LatticeDiffusion\(Li\+\).*microscale of Shells"
    ):
        with_sei(laws=SEI_LAWS | {sei: diffusing})


def test_shells_are_on_the_spheres_that_they_meet():
    """The scale separation says that the layer is in shells; which spheres
    they are on is read from the interfaces."""
    shape = multiscale(SHELLS).resolve(SEI_GEOMETRY)
    assert shape.shells == {sei: graphite}
    assert shape.shell_on(graphite) == sei
    assert shape.shell_on(nmc) is None
    assert multiscale().resolve(GEOMETRY).shells == {}
    assert "SEI: Shells(micro: Li+, e-), on the spheres of graphite" in str(shape)
    # the order in which the phases and the interfaces are given does not matter
    turned = net.PorousLayer(
        "negative electrode",
        [electrolyte, sei, graphite],
        interfaces=[(electrolyte, sei), (sei, graphite)],
    )
    again = multiscale(SHELLS).resolve(net.Stack(turned, SEPARATOR, POSITIVE))
    assert again.shells == shape.shells


def test_shells_meet_their_spheres_and_the_medium_and_nothing_else():
    def geometry(*interfaces, phases=(graphite, sei, electrolyte)):
        layer = net.PorousLayer(
            "negative electrode", list(phases), interfaces=list(interfaces)
        )
        return net.Stack(layer, SEPARATOR, POSITIVE)

    resolve = multiscale(SHELLS).resolve
    # on no spheres
    with pytest.raises(ValueError, match="need to meet one phase of spheres"):
        resolve(geometry((sei, electrolyte), (graphite, electrolyte)))
    # which do not reach the medium
    with pytest.raises(ValueError, match="need to meet 'electrolyte' on their other"):
        resolve(geometry((graphite, sei)))
    # a layer that is cracked: the spheres meet the medium too
    with pytest.raises(NotImplementedError, match="covered in part"):
        resolve(geometry((graphite, sei), (sei, electrolyte), (graphite, electrolyte)))


def test_the_scale_of_the_species_of_a_shell_is_stated():
    with pytest.raises(ValueError, match="scale on which e- of phase 'SEI' moves"):
        with_sei(representation=multiscale({sei: net.Shells(micro=[Li_ion])}))
    along = net.Shells(micro=[Li_ion], macro=[e])
    with pytest.raises(NotImplementedError, match="macroscale of Shells"):
        with_sei(representation=multiscale({sei: along}))


def test_a_phase_that_is_not_resolved_is_refused():
    with pytest.raises(ValueError, match="does not say how SEI is resolved"):
        with_sei(representation=multiscale())
