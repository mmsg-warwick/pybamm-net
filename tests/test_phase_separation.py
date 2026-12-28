"""A particle whose active material changes phase: the lattice gas beyond its
critical interaction parameter, with a gradient energy (Cahn-Hilliard)."""

import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive import (
    GradientEnergy,
    LatticeDiffusion,
    LatticeGas,
    bound_events,
    flat_boundary_value,
    occupancy,
)
from pybamm_net.geometry import Domain, Scale
from pybamm_net.species import Balance, Conservation, Exchange, PotentialBalance

RADIUS = 5e-8  # [m]
C_MAX = 22806.0  # [mol.m-3]
D_0 = 5.9e-18  # [m2.s-1]
LENGTH = 3e-9  # gradient length [m]
BETA = -4.5
TAU = RADIUS**2 / D_0  # diffusion time [s]


def particle(
    n_points=40,
    beta=BETA,
    length=LENGTH,
    outward_flux=0.0,
    y_mean=0.5,
    amplitude=0.01,
    planar=False,
    potential=True,
):
    """One particle, a sphere or a slab of the same size, that starts with the
    profile y_mean + amplitude cos(pi r / R) and exchanges lithium through its
    surface. With ``potential`` its flux is driven by the chemical potential of
    the gradient energy; without, it is along the gradient of y, as before."""
    if planar:
        domain = Domain("negative particle", "r_n", Scale.MICRO)
    else:
        domain = Domain.particle("negative particle", "r_n")
    mixing = LatticeGas(beta)
    energy = GradientEnergy(mixing, length)
    closure = LatticeDiffusion(mixing, C_MAX, D_0)
    y = occupancy("y", mixing, domain)
    r = domain.spatial_variable
    y_init = y_mean + amplitude * np.cos(np.pi * r / RADIUS)
    conservation = Conservation()
    model = pybamm.BaseModel()
    if potential:
        mu = domain.variable("mu")
        balance = PotentialBalance(
            "active material",
            domain,
            y,
            closure.mobility(y),
            site_concentration=C_MAX,
            exchanges=[Exchange(outward_flux)],
            potential=mu,
            potential_law=energy.chemical_potential(y),
        )
        model.initial_conditions.update({mu: mixing.f(y_init)})
        y_surf = flat_boundary_value(y)
        model.variables.update(
            {
                "mu": mu,
                "Surface mu": pybamm.surf(mu),
                # per unit volume of the particle, in units of c_max R T
                "Free energy": pybamm.Integral(energy.free_energy_density(y), r)
                / pybamm.Integral(pybamm.ones_like(y), r),
            }
        )
    else:
        balance = Balance(
            "active material",
            domain,
            y,
            closure.gradient_coefficient(y),
            site_concentration=C_MAX,
            exchanges=[Exchange(outward_flux)],
        )
        y_surf = pybamm.surf(y)
    conservation.add(balance)
    model.rhs.update(conservation.rhs)
    model.algebraic.update(conservation.algebraic)
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions.update({y: y_init})
    model.events = [
        *bound_events("y", y, mixing),
        *bound_events("surface y", y_surf, mixing),
    ]
    model.variables.update(
        {"y": y, "r": r, "Surface y": y_surf, "Mean y": balance.density / C_MAX}
    )
    mesh = pybamm.Mesh(
        pybamm.Geometry(domain.geometry(0, RADIUS)),
        {domain.name: pybamm.Uniform1DSubMesh},
        {domain.spatial_variable: n_points},
    )
    pybamm.Discretisation(mesh, {domain.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    return model


def solve(model, t_end, n_times=101):
    solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
    return solver.solve(model, [0, t_end], t_interp=np.linspace(0, t_end, n_times))


MIXING = LatticeGas(BETA)
BINODAL = MIXING.binodal()
SPINODAL = MIXING.spinodal()
WIDTH = GradientEnergy(MIXING, LENGTH).interface_width()


@pytest.fixture(scope="module")
def slab():
    """A slab started inside the spinodal and left alone, on 80 cells: five
    across the interface."""
    # ten times the hundred that the interface needs to form: with the mobility
    # y^2 (1 - y) the lithium-poor phase is slow to reach its composition
    return solve(particle(80, planar=True), 1000 * TAU)


@pytest.fixture(scope="module")
def sphere():
    """A sphere started inside the spinodal and left alone."""
    return solve(particle(80), 400 * TAU)


@pytest.fixture(scope="module")
def filling():
    """A sphere filled slowly, over a thousand diffusion times, from 0.02."""
    flux = -C_MAX * RADIUS / 3 * 0.96 / (1000 * TAU)
    solution = solve(
        particle(outward_flux=flux, y_mean=0.02, amplitude=0.0), 1000 * TAU, 401
    )
    return flux, solution


# Conservation -------------------------------------------------------------------


def test_the_example_is_inside_the_spinodal_and_resolved():
    assert SPINODAL[0] < 0.5 - 0.01
    assert SPINODAL[1] > 0.5 + 0.01
    width = WIDTH
    assert width == pytest.approx(1.0358 * LENGTH, rel=1e-3)
    # cells across the interface on 40 points
    assert width / (RADIUS / 40) == pytest.approx(2.49, abs=0.01)


@pytest.mark.parametrize("fixture", ["slab", "sphere"])
def test_lithium_is_conserved_at_rest(fixture, request):
    solution = request.getfixturevalue(fixture)
    assert solution.termination == "final time"
    mean = solution["Mean y"].entries
    # the phases separate ...
    assert np.ptp(solution["y"].entries[:, -1]) > 0.97
    # ... and no lithium is made
    np.testing.assert_allclose(mean, mean[0], rtol=0, atol=1e-13)


@pytest.mark.parametrize("n_points", [20, 40])
def test_lithium_follows_the_surface_flux(n_points):
    # through the spinodal and the separation, on a mesh that resolves the
    # interface and on one that does not: d(mean y)/dt = -3 J / (c_max R)
    flux = -C_MAX * RADIUS / 3 * 0.96 / (100 * TAU)
    model = particle(n_points, outward_flux=flux, y_mean=0.02, amplitude=0.0)
    solution = solve(model, 100 * TAU)
    assert solution.termination == "final time"
    exact = 0.02 - 3 * flux * solution.t / (C_MAX * RADIUS)
    assert exact[-1] == pytest.approx(0.98)
    np.testing.assert_allclose(solution["Mean y"].entries, exact, rtol=0, atol=1e-12)


# Thermodynamics -----------------------------------------------------------------


@pytest.mark.parametrize("fixture", ["slab", "sphere"])
def test_free_energy_never_increases_at_rest(fixture, request):
    solution = request.getfixturevalue(fixture)
    energy = solution["Free energy"].entries
    # in units of c_max R T per unit volume: it falls by a tenth of that ...
    assert energy[0] - energy[-1] > 0.1
    # ... and never rises, to the tolerance of the solver
    assert np.diff(energy).max() < 1e-9


def test_a_slab_separates_into_the_binodal(slab):
    y = slab["y"].entries[:, -1]
    assert y.min() == pytest.approx(BINODAL[0], abs=1e-6)
    assert y.max() == pytest.approx(BINODAL[1], abs=1e-6)
    # the two phases have the chemical potential of the common tangent: zero
    np.testing.assert_allclose(slab["mu"].entries[:, -1], 0, atol=2e-4)
    # and half of the slab is in each
    assert np.mean(y > 0.5) == pytest.approx(0.5, abs=0.02)


def test_a_sphere_separates_into_the_binodal_shifted_by_its_curvature(sphere):
    y, mu = sphere["y"].entries[:, -1], sphere["mu"].entries[:, -1]
    # at rest the chemical potential is uniform ...
    assert np.ptp(mu) < 1e-9
    # ... and each phase has it: f(y) = mu away from the interface
    np.testing.assert_allclose(MIXING.f(y[[0, -1]]), mu[0], atol=1e-6)
    # It is not that of the common tangent, zero: the interface is curved, and
    # its energy shifts the potential by about 0.1 R T (2.7 mV) for l / R =
    # 0.06, and the two phases off the binodal by about 1.5e-3.
    assert 0.05 < abs(mu[0]) < 0.15
    for phase, binodal in zip((y.min(), y.max()), BINODAL, strict=True):
        assert 1e-3 < abs(phase - binodal) < 2e-3


def test_the_interface_has_the_width_of_the_gradient_energy():
    solution = solve(particle(160, planar=True), 100 * TAU)
    y = solution["y"].entries[:, -1]
    steepest = np.abs(np.diff(y)).max() / (RADIUS / 160)
    assert np.ptp(y) / steepest == pytest.approx(WIDTH, rel=0.01)


def test_a_uniform_particle_outside_the_spinodal_does_not_separate():
    # between the binodal and the spinodal a uniform particle is metastable
    y_mean = (BINODAL[0] + SPINODAL[0]) / 2
    solution = solve(particle(y_mean=y_mean, amplitude=0.005), 100 * TAU)
    y, mean = solution["y"].entries, solution["Mean y"].entries[-1]
    assert np.ptp(y[:, 0]) == pytest.approx(0.01, rel=0.01)
    assert mean == pytest.approx(y_mean, abs=0.005)
    # the perturbation decays
    np.testing.assert_allclose(y[:, -1], mean, rtol=0, atol=1e-9)


# A particle that is filled ------------------------------------------------------


def test_filling_separates_at_the_spinodal(filling):
    _, solution = filling
    mean, mu = solution["Mean y"].entries, solution["Surface mu"].entries
    # the potential at the surface rises to that of the spinodal and no further
    assert mu.max() == pytest.approx(MIXING.f(SPINODAL[0]), rel=5e-3)
    # which the particle reaches a little before its mean does: it fills from
    # the surface
    assert SPINODAL[0] - 0.01 < mean[mu.argmax()] < SPINODAL[0]


def test_filling_has_a_plateau_at_the_two_phase_equilibrium(filling):
    _, solution = filling
    mean, mu = solution["Mean y"].entries, solution["Surface mu"].entries
    plateau = (mean > 0.2) & (mean < 0.9)
    # within 0.2 R T (5 mV) of the common tangent while the two phases
    # coexist, where the mixing function alone would go from +1.4 to -1.4
    assert np.abs(mu[plateau]).max() < 0.2
    # the shift is that of the curvature of the interface around the
    # lithium-poor core: of one sign, and larger as the core shrinks
    assert mu[plateau][0] < -0.05
    assert mu[plateau][-1] < 1.5 * mu[plateau][0]
    # the surface is in the lithium-rich phase throughout
    assert solution["Surface y"].entries[plateau].min() > BINODAL[1] - 0.01


# The limit without a gap --------------------------------------------------------


@pytest.mark.parametrize("beta", [1.5, 0.0, -1.5])
def test_monotone_without_gradient_energy_is_the_present_balance(beta):
    # Above the critical interaction parameter and with l = 0 the potential is
    # f(y), and the flux -M grad f is -M Gamma / y grad y: what Balance solves.
    assert beta > LatticeGas.BETA_CRITICAL
    flux = -C_MAX * RADIUS / 3 * 0.4 / (2 * TAU)
    arguments = {"beta": beta, "outward_flux": flux, "y_mean": 0.3, "amplitude": 0.0}
    present = solve(particle(potential=False, **arguments), 2 * TAU)["y"].entries
    # the profile is not flat: this is a test of the transport
    assert np.ptp(present[:, -1]) > 0.01
    new = solve(particle(length=0.0, **arguments), 2 * TAU)["y"].entries
    # to the error of the mesh, which test_monotone_limit_converges_with_the_mesh
    # shows to be of second order
    np.testing.assert_allclose(new, present, rtol=0, atol=5e-5)
    # ... and a gradient length that tends to zero tends to it
    differences = [
        np.abs(solve(particle(length=length, **arguments), 2 * TAU)["y"].entries - new)
        for length in (1e-9, 1e-10)
    ]
    assert differences[1].max() < 0.02 * differences[0].max() < 2e-4


def test_monotone_limit_converges_with_the_mesh():
    # the two are different discretisations of one equation
    flux = -C_MAX * RADIUS / 3 * 0.4 / (2 * TAU)
    arguments = {"beta": -1.5, "outward_flux": flux, "y_mean": 0.3, "amplitude": 0.0}
    gaps = []
    for n_points in (20, 40, 80):
        present = solve(particle(n_points, potential=False, **arguments), 2 * TAU)
        new = solve(particle(n_points, length=0.0, **arguments), 2 * TAU)
        gaps.append(np.abs(new["y"].entries - present["y"].entries).max())
    assert gaps[0] < 2e-4
    # second order
    assert gaps[1] < gaps[0] / 3
    assert gaps[2] < gaps[1] / 3


# The mesh -----------------------------------------------------------------------


def test_the_potential_at_rest_converges_with_the_mesh():
    # The chemical potential of a separated sphere at rest, against 160 cells
    # (ten across the interface): within 1 % with five cells across the
    # interface, 4 % with 2.5 and 8 % with 1.2.
    def potential(n_points):
        solution = solve(particle(n_points), 400 * TAU, n_times=3)
        return solution["mu"].entries[0, -1]

    reference = potential(160)
    cells = {n: WIDTH / (RADIUS / n) for n in (20, 40, 80)}
    assert cells[20] < 1.3
    assert 2.4 < cells[40] < 2.6
    assert cells[80] > 4.9
    errors = [abs(potential(n) - reference) / abs(reference) for n in (20, 40, 80)]
    assert errors[2] < 0.01
    assert errors[2] < errors[1] < 0.04
    assert errors[1] < errors[0] < 0.08
