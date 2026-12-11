import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive import (
    LatticeGas,
    SolvationMixture,
    bound_events,
    flat_boundary_value,
    occupancy,
)
from pybamm_net.geometry import Domain


def test_occupancy_takes_bounds_from_mixing_function():
    y_e = occupancy("y_e", SolvationMixture(kappa=4.0), Domain("separator"))
    assert y_e.domain == ["separator"]
    assert [bound.evaluate() for bound in y_e.bounds] == [0.0, 0.5]
    y_s = occupancy("y_s", LatticeGas())
    assert y_s.domain == []
    assert [bound.evaluate() for bound in y_s.bounds] == [0.0, 1.0]


def test_occupancy_in_a_particle_of_an_electrode():
    electrode = Domain("negative electrode", "x_n")
    particle = Domain.particle("negative particle", "r_n", parent=electrode)
    y = occupancy("y", LatticeGas(), particle)
    assert y.domain == ["negative particle"]
    assert y.domains["secondary"] == ["negative electrode"]


def test_bound_events_margin():
    y = occupancy("y", SolvationMixture(kappa=4.0))
    lower, upper = bound_events("y", y, SolvationMixture(kappa=4.0), margin=0.01)
    assert lower.name == "Minimum y"
    assert upper.name == "Maximum y"
    assert lower.expression == pybamm.min(y) - (0.0 + 0.01)
    assert upper.expression == (0.5 - 0.01) - pybamm.max(y)
    default, _ = bound_events("y", y, SolvationMixture(kappa=4.0))
    assert default.expression == pybamm.min(y) - (0.0 + 1e-6)
    with pytest.raises(ValueError, match="margin must be in"):
        bound_events("y", y, SolvationMixture(kappa=4.0), margin=0.25)


def draining_model(with_events):
    """dy/dt = -1 from y = 0.3: leaves the domain of the mixing function at
    t = 0.3."""
    mixing = SolvationMixture(kappa=4.0)
    model = pybamm.BaseModel()
    y = occupancy("y", mixing)
    model.rhs = {y: -pybamm.Scalar(1)}
    model.initial_conditions = {y: pybamm.Scalar(0.3)}
    model.variables = {"y": y}
    if with_events:
        model.events = bound_events("y", y, mixing)
    return model


def test_solver_does_not_enforce_bounds():
    # Documents PyBaMM behaviour: if this fails, bounds have started to be
    # enforced and the strategy in constitutive/variables.py can be revisited.
    solution = pybamm.IDAKLUSolver().solve(draining_model(False), np.linspace(0, 1, 11))
    assert solution.t[-1] == pytest.approx(1.0)
    assert solution["y"].entries[-1] == pytest.approx(-0.7)


def test_bound_events_stop_the_solver():
    solution = pybamm.IDAKLUSolver().solve(draining_model(True), np.linspace(0, 1, 11))
    assert solution.termination == "event: Minimum y"
    assert solution.t[-1] == pytest.approx(0.3, abs=1e-4)
    assert solution["y"].entries.min() >= -1e-8


def test_initial_condition_outside_bounds_is_rejected():
    model = draining_model(False)
    model.initial_conditions = {next(iter(model.rhs)): pybamm.Scalar(0.6)}
    with pytest.raises(pybamm.ModelError, match="outside of variable bounds"):
        pybamm.IDAKLUSolver().solve(model, [0, 0.1])


def test_flat_boundary_value_is_that_of_the_last_cell():
    domain = Domain.particle("negative particle")
    y = occupancy("y", LatticeGas(), domain)
    model = pybamm.BaseModel()
    model.rhs = {y: pybamm.Scalar(0) * y}
    # an interface next to the surface: full in the last cell, empty before it
    r = domain.spatial_variable
    model.initial_conditions = {y: 0.01 + 0.98 * (r > 0.9)}
    model.variables = {
        "flat": flat_boundary_value(y),
        "flat, left": flat_boundary_value(y, "left"),
        "extrapolated": pybamm.surf(y),
    }
    mesh = pybamm.Mesh(
        pybamm.Geometry(domain.geometry(0, 1)),
        {domain.name: pybamm.Uniform1DSubMesh},
        {domain.spatial_variable: 10},
    )
    pybamm.Discretisation(mesh, {domain.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    solution = pybamm.IDAKLUSolver().solve(model, [0, 1])
    values = {name: solution[name].entries[0] for name in model.variables}
    assert values["flat"] == pytest.approx(0.99)
    assert values["flat, left"] == pytest.approx(0.01)
    # a line through the last two cells leaves the domain of the mixing function
    assert values["extrapolated"] == pytest.approx(0.99 + 0.98 / 2)
