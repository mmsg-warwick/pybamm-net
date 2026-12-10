"""Step 4: the particle domain and the homogenisation rule."""

import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import (
    LatticeGas,
    SolvationMixture,
    bound_events,
    occupancy,
)
from homogenised_sei.constitutive.thermodynamics import F
from homogenised_sei.geometry import Domain, sphere_specific_area
from homogenised_sei.species import Balance, Conservation, Exchange
from homogenised_sei.species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE


def discretise(model, lengths, n_points=20):
    """Uniform finite volumes on each domain of ``lengths``."""
    geometry, submeshes, points, methods = {}, {}, {}, {}
    for domain, length in lengths.items():
        geometry |= domain.geometry(0, length)
        submeshes[domain.name] = pybamm.Uniform1DSubMesh
        points[domain.spatial_variable] = n_points
        methods[domain.name] = pybamm.FiniteVolume()
    mesh = pybamm.Mesh(pybamm.Geometry(geometry), submeshes, points)
    pybamm.Discretisation(mesh, methods).process_model(model)
    return model


def solve(model, t_end, n_times=7):
    solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
    return solver.solve(model, [0, t_end], t_interp=np.linspace(0, t_end, n_times))


# A single particle --------------------------------------------------------------

R_PARTICLE = 5e-6  # [m]
C_MAX = 3e4  # [mol.m-3]
D_0 = 1e-14  # [m2.s-1]
Y_0 = 0.8


def single_particle(outward_flux, gradient_coefficient, n_points=20):
    """One particle losing lithium through its surface at a given rate."""
    domain = Domain.particle("negative particle")
    mixing = LatticeGas(beta=1.5)
    y = occupancy("y", mixing, domain)
    balance = Balance(
        ACTIVE_MATERIAL,
        domain,
        y,
        gradient_coefficient(y, mixing),
        site_concentration=C_MAX,
        exchanges=[Exchange(outward_flux)],
    )
    model = pybamm.BaseModel()
    model.rhs = {y: balance.rhs}
    model.boundary_conditions = {y: balance.boundary_conditions}
    model.initial_conditions = {y: pybamm.Scalar(Y_0)}
    model.events = bound_events("y", y, mixing)
    model.variables = {
        "y": y,
        "Surface y": pybamm.surf(y),
        "Mean y": balance.density / C_MAX,
    }
    return discretise(model, {domain: R_PARTICLE}, n_points)


def constant(y, mixing):
    return C_MAX * D_0


def lattice_gas(y, mixing):
    # SEI 2, Eq. (8a): N = -c_max D0 y (1 - y) Gamma grad y
    return C_MAX * D_0 * y * (1 - y) * mixing.Gamma(y)


@pytest.mark.parametrize("gradient_coefficient", [constant, lattice_gas])
@pytest.mark.parametrize("n_points", [5, 20])
def test_surface_flux_is_conserved_exactly(gradient_coefficient, n_points):
    # The mean occupancy must follow the flux whatever the mesh and however K
    # depends on y: d(mean y)/dt = -3 J / (c_max R).
    J = 2e-5
    solution = solve(single_particle(J, gradient_coefficient, n_points), 600)
    exact = Y_0 - 3 * J * solution.t / (C_MAX * R_PARTICLE)
    assert exact[-1] == pytest.approx(0.56)
    np.testing.assert_allclose(solution["Mean y"].entries, exact, rtol=0, atol=1e-11)


def test_quasi_steady_profile():
    # Long after R^2 / D, a constant flux gives y_surf - y_mean = -J R / (5 D c).
    J = 2e-6
    solution = solve(single_particle(J, constant, n_points=40), 5 * R_PARTICLE**2 / D_0)
    difference = solution["Surface y"].entries[-1] - solution["Mean y"].entries[-1]
    assert difference == pytest.approx(-J * R_PARTICLE / (5 * D_0 * C_MAX), rel=2e-3)


N_SPM = 20  # points in each particle


@pytest.fixture(scope="module")
def spm():
    """PyBaMM's single particle model, 1C discharge of the Chen2020 cell, with
    the particles on uniform finite volumes as here (its default is spectral)."""
    model = pybamm.lithium_ion.SPM()
    parameters = pybamm.ParameterValues("Chen2020")
    particles = ["negative particle", "positive particle"]
    simulation = pybamm.Simulation(
        model,
        parameter_values=parameters,
        submesh_types=model.default_submesh_types
        | dict.fromkeys(particles, pybamm.Uniform1DSubMesh),
        spatial_methods=model.default_spatial_methods
        | {particle: pybamm.FiniteVolume() for particle in particles},
        var_pts=model.default_var_pts | {"r_n": N_SPM, "r_p": N_SPM},
        solver=pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12),
    )
    solution = simulation.solve([0, 600], t_interp=np.linspace(0, 600, 7))
    return parameters, solution


@pytest.mark.parametrize(("electrode", "sign"), [("negative", 1), ("positive", -1)])
def test_reproduces_pybamm_single_particle_model(spm, electrode, sign):
    parameters, reference = spm
    Electrode = electrode.capitalize()
    radius = parameters[f"{Electrode} particle radius [m]"]
    c_max = parameters[f"Maximum concentration in {electrode} electrode [mol.m-3]"]
    diffusivity = parameters[f"{Electrode} particle diffusivity [m2.s-1]"]
    area = sphere_specific_area(
        parameters[f"{Electrode} electrode active material volume fraction"], radius
    )
    volume = (
        parameters[f"{Electrode} electrode thickness [m]"]
        * parameters["Electrode width [m]"]
        * parameters["Electrode height [m]"]
    )
    # Anodic-positive interfacial current density: lithium leaves the negative
    # particles on discharge and enters the positive ones.
    j = sign * parameters["Current function [A]"] / (area * volume)

    domain = Domain.particle(f"{electrode} particle", f"r_{electrode[0]}")
    y = occupancy("y", LatticeGas(), domain)
    balance = Balance(
        ACTIVE_MATERIAL,
        domain,
        y,
        gradient_coefficient=c_max * diffusivity,
        site_concentration=c_max,
        exchanges=[Exchange(j / F)],
    )
    model = pybamm.BaseModel()
    model.rhs = {y: balance.rhs}
    model.boundary_conditions = {y: balance.boundary_conditions}
    c_0 = parameters[f"Initial concentration in {electrode} electrode [mol.m-3]"]
    model.initial_conditions = {y: pybamm.Scalar(c_0 / c_max)}
    model.variables = {"c": c_max * y, "Surface c": c_max * pybamm.surf(y)}
    solution = solve(discretise(model, {domain: radius}, N_SPM), 600)

    name = f"X-averaged {electrode} particle"
    np.testing.assert_allclose(
        solution["c"].entries,
        reference[f"{name} concentration [mol.m-3]"].entries,
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        solution["Surface c"].entries,
        reference[f"{name} surface concentration [mol.m-3]"].entries,
        rtol=1e-7,
    )


# Particles in an electrode, exchanging with the electrolyte ----------------------

L_ELECTRODE = 8e-5  # [m]
EPS_S, EPS_E = 0.6, 0.3
C_TOT = 1.6e4  # [mol.m-3]
D_E = 3e-10  # [m2.s-1]
RATE = 1e-4  # [mol.m-2.s-1]


def particles_in_electrolyte():
    """Particles along an electrode and the electrolyte around them, closed to
    the outside. Both balances get the same exchange; the homogenisation rule
    makes it a boundary condition for one and a source for the other."""
    electrode = Domain("negative electrode", "x_n")
    particle = Domain.particle("negative particle", "r_n", parent=electrode)
    solid, liquid = LatticeGas(beta=1.5), SolvationMixture(kappa=4.0)
    y_s = occupancy("y_s", solid, particle)
    y_e = occupancy("y_e", liquid, electrode)
    x = electrode.spatial_variable

    # Lithium leaves the particles where their surface is fuller than the
    # electrolyte is concentrated; any rate law would do here.
    leaving_particle = RATE * (pybamm.surf(y_s) - 4 * y_e)
    area = sphere_specific_area(EPS_S, R_PARTICLE)

    conservation = Conservation()
    conservation.add(
        Balance(
            ACTIVE_MATERIAL,
            particle,
            y_s,
            gradient_coefficient=lattice_gas(y_s, solid),
            site_concentration=C_MAX,
            volume_fraction=EPS_S,
            exchanges=[Exchange(leaving_particle)],
        )
    )
    conservation.add(
        Balance(
            ELECTROLYTE,
            electrode,
            y_e,
            gradient_coefficient=C_TOT * D_E * liquid.Gamma(y_e),
            site_concentration=C_TOT,
            volume_fraction=EPS_E,
            exchanges=[Exchange(-leaving_particle, specific_area=area)],
        )
    )

    model = pybamm.BaseModel()
    model.rhs = conservation.rhs
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions = {
        y_s: pybamm.Scalar(0.5),
        y_e: 0.1 + 0.05 * np.cos(np.pi * x / L_ELECTRODE),
    }
    model.events = [*bound_events("y_s", y_s, solid), *bound_events("y_e", y_e, liquid)]
    model.variables = {
        "y_s": y_s,
        "y_e": y_e,
        "Surface y_s": pybamm.surf(y_s),
        "Lithium in particles [mol.m-2]": conservation.total(ACTIVE_MATERIAL),
        "Lithium in electrolyte [mol.m-2]": conservation.total(ELECTROLYTE),
        "Total lithium [mol.m-2]": conservation.total(ACTIVE_MATERIAL, ELECTROLYTE),
    }
    return discretise(model, {electrode: L_ELECTRODE, particle: R_PARTICLE}, 10)


def test_exchange_between_scales_conserves_lithium():
    solution = solve(particles_in_electrolyte(), 2000, n_times=21)
    assert solution.termination == "final time"
    in_particles = solution["Lithium in particles [mol.m-2]"].entries
    in_electrolyte = solution["Lithium in electrolyte [mol.m-2]"].entries
    total = solution["Total lithium [mol.m-2]"].entries
    assert in_particles[0] == pytest.approx(EPS_S * C_MAX * 0.5 * L_ELECTRODE)
    assert in_electrolyte[0] == pytest.approx(EPS_E * C_TOT * 0.1 * L_ELECTRODE)
    # lithium moves between the phases ...
    assert abs(in_particles[-1] - in_particles[0]) > 1e-3 * in_particles[0]
    # ... and none is lost
    np.testing.assert_allclose(total, total[0], rtol=1e-11)


def test_exchange_between_scales_equilibrates():
    solution = solve(particles_in_electrolyte(), 2e5)
    surface, y_e = solution["Surface y_s"].entries, solution["y_e"].entries
    np.testing.assert_allclose(surface[:, -1], 4 * y_e[:, -1], rtol=1e-6)
    np.testing.assert_allclose(np.ptp(y_e[:, -1]), 0, atol=1e-8)
