"""Step 3: a balance generated from a phase declaration, on one macro domain."""

import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import SolvationMixture, bound_events, occupancy
from homogenised_sei.geometry import Domain
from homogenised_sei.species import Balance, Conservation
from homogenised_sei.species.sei2 import ELECTROLYTE

L = 1e-4  # [m]
D = 1e-10  # [m2.s-1]
C_TOT = 1.6e4  # [mol.m-3]
EPS = 0.4
Y_MEAN, AMPLITUDE = 0.1, 0.05
TAU = L**2 / (np.pi**2 * D)  # decay time of the first cosine mode [s]


def diffusion_model(kappa, n_points=80):
    """Salt diffusing in a closed slab: N = -D c_tot Gamma(y) grad y."""
    domain = Domain("separator")
    mixing = SolvationMixture(kappa=kappa)
    y = occupancy("y", mixing, domain)
    x = domain.spatial_variable

    conservation = Conservation()
    conservation.add(
        Balance(
            ELECTROLYTE,
            domain,
            y,
            flux=-D * C_TOT * mixing.Gamma(y) * pybamm.grad(y),
            site_concentration=C_TOT,
            volume_fraction=EPS,
            boundary_conditions={
                "left": (pybamm.Scalar(0), "Neumann"),
                "right": (pybamm.Scalar(0), "Neumann"),
            },
        )
    )

    model = pybamm.BaseModel()
    model.rhs = conservation.rhs
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions = {y: Y_MEAN + AMPLITUDE * np.cos(np.pi * x / L)}
    model.events = bound_events("y", y, mixing)
    model.variables = {
        "y": y,
        "x": x,
        "Total lithium [mol.m-2]": conservation.total(ELECTROLYTE),
    }

    geometry = pybamm.Geometry(domain.geometry(0, L))
    mesh = pybamm.Mesh(
        geometry, {domain.name: pybamm.Uniform1DSubMesh}, {domain.coordinate: n_points}
    )
    pybamm.Discretisation(mesh, {domain.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    return model


def solve(model):
    solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)
    # IDAKLU reports its own time steps unless told where to interpolate.
    return solver.solve(model, [0, 3 * TAU], t_interp=np.linspace(0, 3 * TAU, 31))


def test_linear_diffusion_matches_analytical_solution():
    # Dilute limit, Gamma = 1: the cosine mode decays as exp(-t / (eps tau)).
    solution = solve(diffusion_model(kappa=0.0))
    assert solution.termination == "final time"
    x = solution["x"].entries[:, 0]
    exact = Y_MEAN + AMPLITUDE * np.outer(
        np.cos(np.pi * x / L), np.exp(-solution.t / (EPS * TAU))
    )
    # second-order finite volumes on 80 points
    np.testing.assert_allclose(solution["y"].entries, exact, atol=2e-5)


@pytest.mark.parametrize("kappa", [0.0, 4.0])
def test_total_lithium_is_conserved(kappa):
    solution = solve(diffusion_model(kappa))
    total = solution["Total lithium [mol.m-2]"].entries
    assert total[0] == pytest.approx(EPS * C_TOT * Y_MEAN * L, rel=1e-12)
    np.testing.assert_allclose(total, total[0], rtol=1e-7)


def test_nonlinear_diffusion_relaxes_faster_and_to_the_mean():
    # Gamma_e > 1 for kappa > 0, so the profile flattens faster than when dilute.
    dilute = solve(diffusion_model(0.0))["y"].entries
    solvated = solve(diffusion_model(4.0))["y"].entries
    spread = np.ptp(solvated, axis=0)
    assert np.all(np.diff(spread) < 0)
    assert np.all(spread[1:] < np.ptp(dilute, axis=0)[1:])
    long_run = pybamm.IDAKLUSolver().solve(diffusion_model(4.0), [0, 40 * TAU])
    np.testing.assert_allclose(long_run["y"].entries[:, -1], Y_MEAN, rtol=1e-6)
