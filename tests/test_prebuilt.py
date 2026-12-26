"""The prebuilt cells, their parameter sets, and the Doyle-Fuller-Newman model
that the cell without a layer amounts to."""

from pathlib import Path

import numpy as np
import pybamm
import pytest

import pybamm_net as net
from pybamm_net.constitutive.thermodynamics import F, R
from pybamm_net.prebuilt import cells

REFERENCE = np.load(Path(__file__).parent / "data" / "reference.npz")
T_END = 720  # [s]
DFN_POINTS = {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}
POINTS = {
    "x_negative_electrode": 20,
    "x_separator": 10,
    "x_positive_electrode": 20,
    "r_graphite_particle": 20,
    "r_NMC_particle": 20,
}


@pytest.fixture(scope="module")
def cell():
    return net.FullCell()


@pytest.fixture(scope="module")
def with_sei():
    return net.FullCellWithSEI()


# The cells and their parameter sets -------------------------------------------------


@pytest.mark.parametrize(
    ("make", "parameter_set"),
    [(net.FullCell, "LGM50_NET"), (net.FullCellWithSEI, "LGM50_NET_SEI")],
)
def test_default_parameters_are_those_of_the_set(make, parameter_set):
    model = make()
    values = net.parameter_sets[parameter_set]()
    assert dict(model.default_parameter_values) == dict(pybamm.ParameterValues(values))
    # every parameter of the model has a value, and the set has no other
    assert set(model.default_parameter_values.keys()) == set(
        model.parameter_descriptions
    )


def test_default_parameters_are_a_copy(cell):
    values = cell.default_parameter_values
    values["Current function [A]"] = 1.0
    assert cell.default_parameter_values["Current function [A]"] == 5.0


def test_a_model_made_without_parameters_has_no_default():
    model = net.Model.from_definition(
        net.FullCell().definition, net.FullCell().representation
    )
    assert len(model.default_parameter_values.keys()) == 0


def test_cells_solve_as_they_are(cell, with_sei):
    for model in (cell, with_sei):
        solution = pybamm.Simulation(model).solve([0, 600])
        assert solution.termination == "final time"
        assert solution["Voltage [V]"].entries[-1] == pytest.approx(3.50, abs=0.01)


def test_cell_with_sei_is_the_cell_with_a_layer_added(cell, with_sei):
    assert set(cell.phases) < set(with_sei.phases)
    assert cells.positive_intercalation in with_sei.reactions
    assert cells.negative_intercalation not in with_sei.reactions
    assert with_sei.placements[cells.formation] == (
        "where SEI meets electrolyte: the outer face of its shells"
    )
    # the layer is one more phase of the negative electrode, in shells; the
    # rest of the geometry and of the scale separation is the same
    assert (
        with_sei.definition.geometry.layers[1:] == cell.definition.geometry.layers[1:]
    )
    resolution = with_sei.representation.resolution
    assert resolution == cell.representation.resolution | cells.SEI_RESOLUTION
    assert with_sei.shape.shells == {cells.sei: cells.graphite}
    assert cell.shape.shells == {}
    assert cell.name == "full cell"
    assert with_sei.name == "full cell with SEI"


def test_layer_starts_where_its_parameter_set_says(with_sei):
    """The Gibbs energies of the reactions of the layer are taken from the
    initial state: all at rest but formation, which is 6 R T / F above."""
    values = with_sei.default_parameter_values
    values.update(
        {
            "Current function [A]": 0.0,
            "Formation exchange-current density [A.m-2]": 1e-30,
        }
    )
    rest = pybamm.Simulation(with_sei, parameter_values=values).solve([0, 60])
    for reaction in ("SEI intercalation", "Ion transfer", "Positive intercalation"):
        np.testing.assert_allclose(
            rest[f"{reaction} overpotential [V]"].entries, 0, atol=1e-9
        )
    np.testing.assert_allclose(
        rest["Formation overpotential [V]"].entries, 6 * R * 298.15 / F, atol=1e-9
    )
    # the layer is at the potential of the electrolyte
    np.testing.assert_allclose(
        rest["SEI electrostatic potential at outer face [V]"].entries,
        rest["Electrolyte electrostatic potential [V]"].entries[:20],
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "name", ["Voltage [V]", "SEI thickness [m]", "Total SEI product in SEI [mol]"]
)
def test_cell_with_sei_is_the_one_assembled_by_hand(with_sei, name):
    """A month at rest, against the cell of version 0.1.0."""
    month = 30 * 24 * 3600
    values = with_sei.default_parameter_values
    values["Current function [A]"] = 0.0
    solution = pybamm.Simulation(
        with_sei,
        parameter_values=values,
        var_pts={
            "x_negative_electrode": 8,
            "x_separator": 4,
            "x_positive_electrode": 8,
            "r_graphite_particle": 10,
            "r_NMC_particle": 10,
            "xi_SEI": 10,
        },
        solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12),
    ).solve([0, month], t_interp=np.linspace(0, month, 7))
    np.testing.assert_allclose(
        solution[name].entries, REFERENCE[f"storage: {name}"], rtol=1e-6
    )


# The DFN that the cell amounts to -----------------------------------------------------


def dfn_pair(cell, refinement=1):
    """The cell, and PyBaMM's DFN with the parameters that the cell amounts
    to, on the same uniform finite volumes."""
    solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)
    t = np.linspace(0, T_END, 7)

    def refined(points):
        return {k: n * (refinement if "x" in k else 1) for k, n in points.items()}

    ours = pybamm.Simulation(cell, var_pts=refined(POINTS), solver=solver).solve(
        [0, T_END], t_interp=t
    )
    dfn = pybamm.lithium_ion.DFN()
    submeshes = dict(dfn.default_submesh_types)
    methods = dict(dfn.default_spatial_methods)
    for domain in submeshes:
        if domain != "current collector":
            submeshes[domain] = pybamm.Uniform1DSubMesh
            methods[domain] = pybamm.FiniteVolume()
    theirs = pybamm.Simulation(
        dfn,
        parameter_values=net.dfn_parameter_values(cell),
        var_pts=refined(DFN_POINTS),
        submesh_types=submeshes,
        spatial_methods=methods,
        solver=solver,
    ).solve([0, T_END], t_interp=t)
    return ours, theirs


@pytest.fixture(scope="module")
def dfn(cell):
    return dfn_pair(cell)


def newman_potential(solution, values):
    """The potential of the electrolyte that a reference electrode of lithium
    would measure, from the electrostatic one."""
    kappa = values["Electrolyte solvation number [-]"]
    c_tot = values["Maximum concentration in electrolyte [mol.m-3]"]

    def f(c):
        return np.log(c / c_tot) - kappa * np.log(1 - 2 * c / c_tot)

    c = solution["Electrolyte concentration of Li+ [mol.m-3]"].entries
    c_ref = values["Initial concentration in electrolyte [mol.m-3]"]
    thermal = R * values["Reference temperature [K]"] / F
    return solution["Electrolyte electrostatic potential [V]"].entries + thermal * (
        f(c) - f(c_ref)
    )


def test_dfn_with_the_parameters_of_the_cell_is_the_cell(cell, dfn):
    """The two average the conductivity differently where the porosity jumps,
    which leaves a first-order difference in the potentials."""
    ours, theirs = dfn
    assert ours.termination == theirs.termination == "final time"
    voltage = np.abs(ours["Voltage [V]"].entries - theirs["Voltage [V]"].entries)
    assert voltage.max() < 1e-3
    for name, dfn_name, tolerance in (
        (
            "Electrolyte concentration of Li+ [mol.m-3]",
            "Electrolyte concentration [mol.m-3]",
            0.05,
        ),
        (
            "Graphite surface occupancy of Li",
            "Negative particle surface stoichiometry",
            2e-4,
        ),
        (
            "NMC surface occupancy of Li",
            "Positive particle surface stoichiometry",
            2e-4,
        ),
        ("Graphite occupancy of Li", "Negative particle stoichiometry", 2e-4),
        (
            "Negative intercalation current density [A.m-2]",
            "Negative electrode interfacial current density [A.m-2]",
            1e-2,
        ),
    ):
        difference = np.abs(ours[name].entries - theirs[dfn_name].entries).max()
        assert difference < tolerance, name
    potential = newman_potential(ours, cell.default_parameter_values)
    assert np.abs(potential - theirs["Electrolyte potential [V]"].entries).max() < 1e-3


def test_difference_from_the_dfn_falls_with_the_mesh(cell, dfn):
    def difference(pair):
        ours, theirs = pair
        return np.abs(ours["Voltage [V]"].entries - theirs["Voltage [V]"].entries).max()

    assert difference(dfn_pair(cell, refinement=2)) < 0.55 * difference(dfn)


def test_dfn_parameters_are_written_with_those_of_the_cell(cell):
    values = net.dfn_parameter_values(cell)
    ours = cell.default_parameter_values
    assert set(ours.keys()) < set(values.keys())
    for name in ("Negative electrode thickness [m]", "Separator porosity"):
        assert values[name] == ours[name]
    assert (
        values["Maximum concentration in positive electrode [mol.m-3]"]
        == (ours["Maximum concentration in NMC [mol.m-3]"])
    )

    # the open-circuit potentials are those at which the reactions are at rest
    # in the electrolyte as it starts: their difference is the voltage at rest
    def ocp(side, phase):
        sto = (
            ours[f"Initial concentration in {phase} [mol.m-3]"]
            / ours[f"Maximum concentration in {phase} [mol.m-3]"]
        )
        return values.evaluate(values[f"{side} electrode OCP [V]"](pybamm.Scalar(sto)))

    rest = ours.copy()
    rest["Current function [A]"] = 0.0
    voltage = pybamm.Simulation(cell, parameter_values=rest).solve([0, 1])
    assert ocp("Positive", "NMC") - ocp("Negative", "graphite") == pytest.approx(
        voltage["Voltage [V]"].entries[0], abs=1e-9
    )
    # the properties of the electrolyte have its thermodynamic factor
    c = pybamm.Scalar(1000.0)
    T = pybamm.Scalar(298.15)
    gamma = 1 + 2 * 4.0 * (1000 / 16910) / (1 - 2 * 1000 / 16910)
    assert values.evaluate(values["Thermodynamic factor"](c, T)) == pytest.approx(gamma)
    assert values.evaluate(
        values["Electrolyte diffusivity [m2.s-1]"](c, T)
    ) == pytest.approx(1.15e-10 * gamma)
    assert values.evaluate(
        values["Electrolyte conductivity [S.m-1]"](c, T)
    ) == pytest.approx(F * 9.833e-9 * 1000)


def test_dfn_parameters_take_other_values(cell):
    values = cell.default_parameter_values
    values["NMC conductivity [S.m-1]"] = 1.0
    dfn = net.dfn_parameter_values(cell, values)
    assert dfn["Positive electrode conductivity [S.m-1]"] == 1.0


def test_only_a_dfn_has_dfn_parameters(cell, with_sei):
    with pytest.raises(ValueError, match="not a Multiscale model without shells"):
        net.dfn_parameter_values(with_sei)
    values = cell.default_parameter_values
    values["Negative intercalation charge-transfer coefficient [-]"] = 0.3
    with pytest.raises(ValueError, match=r"charge-transfer coefficient .* is not 1/2"):
        net.dfn_parameter_values(cell, values)


@pytest.mark.parametrize("cell", [net.FullCell, net.FullCellWithSEI])
def test_a_prebuilt_cell_is_a_model_and_adds_nothing_to_it(cell):
    assert issubclass(cell, net.Model)
    own = {name for name in vars(cell) if not name.startswith("__")}
    assert own == set()
