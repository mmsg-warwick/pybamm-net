"""Step 11: balances on a spherical shell of changing thickness."""

import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import (
    LatticeGas,
    TwoCarrierTransport,
    transference_number_without_coupling,
)
from homogenised_sei.constitutive.thermodynamics import F
from homogenised_sei.geometry import Domain, Shell
from homogenised_sei.species import Balance, ChargeBalance, Conservation, Exchange
from homogenised_sei.species.sei2 import ELECTROLYTE, SEI

ZETA = 2e-8  # particle radius [m]: small, so that the curvature matters
L_0 = 1e-8  # thickness [m]
C_TOT = 1000.0  # [mol.m-3]
K = 1e-17 * C_TOT  # [mol.m-1.s-1]
Y_0 = 0.3
TAU = L_0**2 * C_TOT / K  # diffusion time across the layer [s]


def discretise(model, shell, n_points, parent=None):
    geometry = dict(shell.geometry)
    submeshes = {shell.domain.name: pybamm.Uniform1DSubMesh}
    methods = {shell.domain.name: pybamm.FiniteVolume()}
    var_pts = {shell.xi: n_points}
    if parent is not None:
        geometry |= parent.geometry(0, 1e-4)
        submeshes[parent.name] = pybamm.Uniform1DSubMesh
        methods[parent.name] = pybamm.FiniteVolume()
        var_pts[parent.spatial_variable] = 4
    mesh = pybamm.Mesh(pybamm.Geometry(geometry), submeshes, var_pts)
    pybamm.Discretisation(mesh, methods).process_model(model)
    return model


def solve(model, t_end, n_times=9):
    solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
    return solver.solve(model, [0, t_end], t_interp=np.linspace(0, t_end, n_times))


# Geometry -----------------------------------------------------------------------


def test_shell_fields():
    domain = Shell.coordinate_domain("layer", "xi")
    shell = Shell(domain, ZETA, L_0, thickness_rate=2e-12)
    assert shell.outer_area_ratio == pytest.approx((1 + L_0 / ZETA) ** 2)
    assert shell.volume == pytest.approx(((ZETA + L_0) ** 3 - ZETA**3) / (3 * ZETA**2))
    assert shell.grows
    assert not Shell(domain, ZETA, L_0).grows


def shell_fields(n_points=200, rate=2e-12):
    """The fields of a shell evaluated on a mesh."""
    domain = Shell.coordinate_domain("layer", "xi")
    shell = Shell(domain, ZETA, L_0, thickness_rate=rate)
    model = pybamm.BaseModel()
    u = domain.variable("u")
    model.rhs = {u: pybamm.Scalar(0)}
    model.initial_conditions = {u: pybamm.Scalar(1)}
    model.variables = {
        "xi": shell.xi,
        "a": shell.area_ratio,
        "w": shell.weight,
        "w rate": shell.weight_rate,
        "volume": shell.integral(u),
    }
    discretise(model, shell, n_points)
    solution = solve(model, 1.0, 2)
    return shell, {name: solution[name].entries[..., 0] for name in model.variables}


def test_shell_metric_on_a_mesh():
    shell, fields = shell_fields()
    xi = fields["xi"]
    r = ZETA + xi * L_0
    np.testing.assert_allclose(fields["a"], (r / ZETA) ** 2, rtol=1e-12)
    np.testing.assert_allclose(fields["w"], L_0 * (r / ZETA) ** 2, rtol=1e-12)
    # the integral of the weight is the volume of the shell per unit area
    assert fields["volume"] == pytest.approx(shell.volume, rel=1e-5)


def test_weight_rate_is_the_time_derivative_of_the_weight():
    rate, dt = 2e-12, 1e-3
    _, fields = shell_fields(rate=rate)
    xi = fields["xi"]

    def weight(thickness):
        return thickness * (1 + xi * thickness / ZETA) ** 2

    finite_difference = (weight(L_0 + rate * dt) - weight(L_0 - rate * dt)) / (2 * dt)
    np.testing.assert_allclose(fields["w rate"], finite_difference, rtol=1e-6)


def test_shell_needs_its_own_kind_of_domain():
    with pytest.raises(ValueError, match="cannot carry a shell"):
        Shell(Domain.particle("particle", "r"), ZETA, L_0)
    with pytest.raises(ValueError, match="cannot carry a shell"):
        Shell(Domain("separator"), ZETA, L_0)


# Mass balance on a fixed shell ---------------------------------------------------


def fixed_shell(flux_in, flux_out, n_points=40, t_end=5 * TAU):
    """Diffusion across a shell with given fluxes through its faces: into it at
    the inner face, out of it at the outer one [mol.m-2.s-1]."""
    domain = Shell.coordinate_domain("layer", "xi")
    shell = Shell(domain, ZETA, L_0, specific_area=1.0)
    y = domain.variable("y")
    conservation = Conservation()
    conservation.add(
        Balance(
            SEI,
            shell,
            y,
            gradient_coefficient=K,
            site_concentration=C_TOT,
            exchanges=[
                Exchange(pybamm.Scalar(-flux_in), side="left"),
                Exchange(pybamm.Scalar(flux_out), side="right"),
            ],
        )
    )
    model = pybamm.BaseModel()
    model.rhs = conservation.rhs
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions = {y: pybamm.Scalar(Y_0)}
    model.variables = {
        "y": y,
        "xi": shell.xi,
        "Stored [mol.m-2]": shell.integral(C_TOT * y),
        "Density [mol.m-3]": conservation[SEI, domain].density,
    }
    discretise(model, shell, n_points)
    return shell, solve(model, t_end)


@pytest.mark.parametrize("n_points", [5, 40])
def test_what_is_stored_follows_the_fluxes_through_the_faces(n_points):
    """Per unit area of the particle, the layer gains the flux at its inner
    face and loses that at its outer face times the area ratio: exactly, on
    any mesh."""
    flux_in, flux_out = 3e-7, 1e-7
    shell, solution = fixed_shell(flux_in, flux_out, n_points, t_end=0.2 * TAU)
    stored = solution["Stored [mol.m-2]"].entries
    expected = stored[0] + (flux_in - shell.outer_area_ratio * flux_out) * solution.t
    np.testing.assert_allclose(stored, expected, rtol=1e-9)
    # the density per unit volume of electrode is the specific area times it
    np.testing.assert_allclose(solution["Density [mol.m-3]"].entries, stored)


def test_steady_diffusion_across_a_shell_is_a_plus_b_over_r():
    """With the same lithium entering and leaving, the profile settles to
    y = A + B / r, with -K dy/dr = flux_in (zeta / r)^2."""
    flux_in = 3e-7
    a_1 = (1 + L_0 / ZETA) ** 2
    errors = []
    for n_points in (20, 40):
        _, solution = fixed_shell(flux_in, flux_in / a_1, n_points, t_end=20 * TAU)
        r = ZETA + solution["xi"].entries[:, 0] * L_0
        y = solution["y"].entries[:, -1]
        B = flux_in * ZETA**2 / K
        shape = B / r
        errors.append(np.abs((y - y.mean()) - (shape - shape.mean())).max())
        assert np.ptp(y) == pytest.approx(B * (1 / r[0] - 1 / r[-1]), rel=1e-2)
    assert errors[1] < 0.3 * errors[0]  # second order


# Mass balance on a growing shell --------------------------------------------------


def growing_shell(rate, flux_out=0.0, n_points=20, parent=False, t_end=TAU):
    """A shell that grows at a given rate, closed at its inner face."""
    electrode = Domain("negative electrode", "x_n") if parent else None
    domain = Shell.coordinate_domain("negative particle layer", "xi", electrode)
    y = domain.variable("y")
    if parent:
        thickness = electrode.variable("Thickness [m]")
        x = electrode.spatial_variable
        thickness_rate = rate * (1 + x / 1e-4)  # faster on the right
    else:
        thickness = pybamm.Variable("Thickness [m]")
        thickness_rate = pybamm.Scalar(rate)
    shell = Shell(domain, ZETA, thickness, thickness_rate, specific_area=1.0)
    conservation = Conservation()
    conservation.add(
        Balance(
            SEI,
            shell,
            y,
            gradient_coefficient=K * (1 + y),
            site_concentration=C_TOT,
            exchanges=[Exchange(pybamm.Scalar(flux_out), side="right")],
        )
    )
    model = pybamm.BaseModel()
    model.rhs = {**conservation.rhs, thickness: thickness_rate}
    model.boundary_conditions = conservation.boundary_conditions
    xi = shell.xi
    model.initial_conditions = {
        y: Y_0 * (1 + 0.2 * np.cos(np.pi * xi)),
        thickness: pybamm.Scalar(L_0),
    }
    model.variables = {
        "y": y,
        "Thickness [m]": thickness,
        "Stored [mol.m-2]": shell.integral(C_TOT * y),
        "Outer area ratio": shell.outer_area_ratio,
    }
    discretise(model, shell, n_points, parent=electrode)
    return solve(model, t_end)


@pytest.mark.parametrize("n_points", [5, 20])
@pytest.mark.parametrize("parent", [False, True])
def test_a_closed_shell_keeps_its_lithium_as_it_grows(n_points, parent):
    """Nothing crosses either face, so what is stored stays put while the layer
    doubles in thickness and the lithium in it is diluted: on any mesh, and
    with the thickness varying along an electrode."""
    solution = growing_shell(L_0 / TAU, n_points=n_points, parent=parent)
    stored = solution["Stored [mol.m-2]"].entries
    np.testing.assert_allclose(stored, stored[..., :1] + 0 * stored, rtol=1e-8)
    thickness = solution["Thickness [m]"].entries
    assert thickness.max() > 1.9 * L_0
    assert solution["y"].entries[..., -1].max() < 0.6 * Y_0


def test_a_layer_that_diffuses_fast_is_diluted_evenly_by_its_growth():
    """A closed face that moves leaves room behind it, which the lithium fills
    by diffusing. When it diffuses much faster than the layer grows, the layer
    stays nearly uniform, with c = c_0 V_0 / V and V the volume of the shell."""
    t_end = 200 * TAU
    domain = Shell.coordinate_domain("layer", "xi")
    y = domain.variable("y")
    thickness = pybamm.Variable("Thickness [m]")
    rate = pybamm.Scalar(L_0 / t_end)
    shell = Shell(domain, ZETA, thickness, rate)
    balance = Balance(SEI, shell, y, gradient_coefficient=K, site_concentration=C_TOT)
    model = pybamm.BaseModel()
    model.rhs = {y: balance.rhs, thickness: rate}
    model.boundary_conditions = {y: balance.boundary_conditions}
    model.initial_conditions = {y: pybamm.Scalar(Y_0), thickness: pybamm.Scalar(L_0)}
    model.variables = {"y": y, "Thickness [m]": thickness}
    discretise(model, shell, 10)
    solution = solve(model, t_end)

    def volume(thickness):
        return (ZETA + thickness) ** 3 - ZETA**3

    expected = Y_0 * volume(L_0) / volume(solution["Thickness [m]"].entries)
    y = solution["y"].entries
    np.testing.assert_allclose(y, np.broadcast_to(expected, y.shape), rtol=1e-2)
    assert expected[-1] < 0.4 * Y_0


def test_shell_with_a_parent_needs_a_particle_name():
    electrode = Domain("negative electrode", "x_n")
    with pytest.raises(ValueError, match="'particle' in it"):
        Shell.coordinate_domain("negative SEI", "xi", parent=electrode)


@pytest.mark.parametrize("n_points", [5, 20])
def test_a_flux_through_the_moving_face_is_relative_to_the_face(n_points):
    """What a reaction on the outer face takes is what the layer loses, however
    fast the face moves."""
    flux_out = 2e-7
    solution = growing_shell(0.5 * L_0 / TAU, flux_out, n_points, t_end=0.3 * TAU)
    stored = solution["Stored [mol.m-2]"].entries
    area = solution["Outer area ratio"].entries
    t = solution.t
    lost = (
        np.concatenate([[0.0], np.cumsum(np.diff(t) * (area[1:] + area[:-1]) / 2)])
        * flux_out
    )
    # the area ratio grows in time, and is integrated by the trapezium rule
    np.testing.assert_allclose(stored, stored[0] - lost, rtol=1e-5)


# Charge balance on a shell --------------------------------------------------------


def layer_closure():
    molar_conductivity = 1.5e-7
    D = 1e-20
    return TwoCarrierTransport(
        LatticeGas(),
        C_TOT,
        D=D,
        lambda_=molar_conductivity / F,
        t_plus=transference_number_without_coupling(D, molar_conductivity),
    )


def potential_in_a_shell(j_out, y_profile, n_points):
    """The potential of a layer of given composition that carries the current
    density ``j_out`` out of its outer face, earthed at its inner face."""
    domain = Shell.coordinate_domain("layer", "xi")
    shell = Shell(domain, ZETA, L_0)
    closure = layer_closure()
    y = y_profile(shell.xi)
    phi = domain.variable("phi")
    balance = ChargeBalance(
        SEI,
        shell,
        phi,
        closure.conductivity(y),
        boundary_potentials={"left": pybamm.Scalar(0)},
        boundary_currents={"right": pybamm.Scalar(j_out)},
    )
    model = pybamm.BaseModel()
    model.algebraic = {phi: balance.algebraic}
    model.boundary_conditions = {phi: balance.boundary_conditions}
    model.initial_conditions = {phi: pybamm.Scalar(0)}
    model.variables = {
        "phi": phi,
        "xi": shell.xi,
        "Outer potential [V]": pybamm.boundary_value(phi, "right"),
        "Current [A.m-2]": balance.current,
    }
    discretise(model, shell, n_points)
    return shell, closure, solve(model, 1.0, 2)


def test_potential_across_a_uniform_shell_is_the_closed_form():
    """i = j (R / r)^2, so the drop is j R^2 (1 / zeta - 1 / R) / sigma, which
    is what potential_drop gives for that ohmic integral."""
    j_out, y = 0.5, 0.4
    outer = ZETA + L_0
    errors = []
    for n_points in (10, 20):
        _, closure, solution = potential_in_a_shell(
            j_out, lambda xi: y + 0 * xi, n_points
        )
        ohmic = j_out * outer**2 * (1 / ZETA - 1 / outer) / closure.conductivity(y)
        exact = closure.potential_drop(ohmic, y, y)
        solved = solution["Outer potential [V]"].entries[-1]
        errors.append(abs(solved - exact))
        assert solved == pytest.approx(exact, rel=1e-2)
    assert errors[1] < 0.3 * errors[0]


def test_current_in_a_shell_falls_as_one_over_r_squared():
    j_out = 0.5
    _, _, solution = potential_in_a_shell(j_out, lambda xi: 0.3 + 0.2 * xi, 40)
    current = solution["Current [A.m-2]"]
    xi = np.linspace(0.05, 0.95, 7)
    r = ZETA + xi * L_0
    np.testing.assert_allclose(
        current(t=1.0, x=xi).ravel(), j_out * ((ZETA + L_0) / r) ** 2, rtol=1e-6
    )


def test_balances_on_a_shell_check_their_scale():
    domain = Shell.coordinate_domain("layer", "xi")
    shell = Shell(domain, ZETA, L_0)
    with pytest.raises(ValueError, match="macroscale but"):
        Balance(ELECTROLYTE, shell, domain.variable("y"), K, C_TOT)
    balance = Balance(SEI, shell, domain.variable("y"), K, C_TOT)
    with pytest.raises(ValueError, match="needs a specific_area"):
        _ = balance.density


@pytest.mark.parametrize("j_out", [0.5, 0.0])
def test_solved_potential_is_the_closed_form_with_a_composition_gradient(j_out):
    """With the occupancy varying across the layer the current has its
    diffusion part too. The potential solved for on the shell then matches
    potential_drop, the current law integrated by hand; at zero current what
    is left is the diffusion potential."""
    slope = 0.2  # dy/dxi
    closure = layer_closure()
    outer = ZETA + L_0

    def y_exact(xi):
        return 0.3 + slope * xi

    r = np.linspace(ZETA, outer, 20001)
    integrand = (
        j_out * (outer / r) ** 2 / closure.conductivity(y_exact((r - ZETA) / L_0))
    )
    ohmic = np.sum(np.diff(r) * (integrand[1:] + integrand[:-1]) / 2)
    exact = closure.potential_drop(ohmic, y_exact(0.0), y_exact(1.0))

    errors = []
    for n_points in (20, 40):
        domain = Shell.coordinate_domain("layer", "xi")
        shell = Shell(domain, ZETA, L_0)
        y, phi = domain.variable("y"), domain.variable("phi")
        diffusion = shell.per_thickness(closure.diffusion_current(y))
        at_face = closure.diffusion_coefficient(y_exact(1.0)) * slope / L_0
        balance = ChargeBalance(
            SEI,
            shell,
            phi,
            closure.conductivity(y),
            boundary_potentials={"left": pybamm.Scalar(0)},
            boundary_currents={"right": pybamm.Scalar(j_out)},
            drift=diffusion,
            boundary_drifts={"right": -at_face},
        )
        model = pybamm.BaseModel()
        model.rhs = {y: pybamm.Scalar(0)}  # the composition is held
        model.algebraic = {phi: balance.algebraic}
        gradient = (pybamm.Scalar(slope), "Neumann")
        model.boundary_conditions = {
            y: {"left": gradient, "right": gradient},
            phi: balance.boundary_conditions,
        }
        model.initial_conditions = {y: y_exact(shell.xi), phi: pybamm.Scalar(0)}
        model.variables = {"Outer potential [V]": pybamm.boundary_value(phi, "right")}
        discretise(model, shell, n_points)
        solved = solve(model, 1.0, 2)["Outer potential [V]"].entries[-1]
        errors.append(abs(solved - exact))
        assert solved == pytest.approx(exact, rel=2e-3)
    assert errors[1] < 0.35 * errors[0]
    assert abs(exact) > 5e-3  # the drop is not small: about 10 mV of it is diffusion


@pytest.mark.parametrize("extrapolated", [True, False])
def test_boundary_drift_takes_the_extrapolated_coefficient(extrapolated):
    """With a steep occupancy the current is a small difference between its
    ohmic and diffusion parts. The current through the layer is the one given
    only if the drift at the face is written as the scheme evaluates it, with
    the coefficient extrapolated to the face; with the coefficient at the
    occupancy of the face it is off, the more so the smaller the current is
    next to its two parts."""
    slope, j_out = -0.2, 20.0
    closure = layer_closure()
    domain = Shell.coordinate_domain("layer", "xi")
    shell = Shell(domain, ZETA, L_0)
    y, phi = domain.variable("y"), domain.variable("phi")
    if extrapolated:
        coefficient = pybamm.BoundaryValue(closure.diffusion_coefficient(y), "right")
    else:
        coefficient = closure.diffusion_coefficient(0.5 + slope)
    balance = ChargeBalance(
        SEI,
        shell,
        phi,
        closure.conductivity(y),
        boundary_potentials={"left": pybamm.Scalar(0)},
        boundary_currents={"right": pybamm.Scalar(j_out)},
        drift=shell.per_thickness(closure.diffusion_current(y)),
        boundary_drifts={"right": -coefficient * slope / L_0},
    )
    model = pybamm.BaseModel()
    model.rhs = {y: pybamm.Scalar(0)}
    model.algebraic = {phi: balance.algebraic}
    gradient = (pybamm.Scalar(slope), "Neumann")
    model.boundary_conditions = {
        y: {"left": gradient, "right": gradient},
        phi: balance.boundary_conditions,
    }
    model.initial_conditions = {y: 0.5 + slope * shell.xi, phi: pybamm.Scalar(0)}
    model.variables = {"Current [A.m-2]": balance.current}
    discretise(model, shell, 40)
    xi = 0.5
    through = solve(model, 1.0, 2)["Current [A.m-2]"](t=1.0, x=xi)
    expected = j_out * ((ZETA + L_0) / (ZETA + xi * L_0)) ** 2
    if extrapolated:
        assert through == pytest.approx(expected, rel=1e-6)
    else:
        assert abs(through / expected - 1) > 1e-4


def ohmic_drop_error(resistive, n_points, depleted=True):
    """Error of the potential across a layer whose occupancy rises linearly
    from its inner face, where it is nearly empty when ``depleted``, with the
    current given at the outer face."""
    closure = layer_closure()
    j_out, outer = 0.5, ZETA + L_0
    y_in, y_out = (0.002, 0.1) if depleted else (0.3, 0.5)

    def y_exact(xi):
        return y_in + (y_out - y_in) * xi

    r = ZETA + L_0 * np.linspace(0, 1, 200001)
    integrand = (
        j_out * (outer / r) ** 2 / closure.conductivity(y_exact((r - ZETA) / L_0))
    )
    exact = -np.sum(np.diff(r) * (integrand[1:] + integrand[:-1]) / 2)

    domain = Shell.coordinate_domain("layer", "xi")
    shell = Shell(domain, ZETA, L_0)
    y, psi = domain.variable("y"), domain.variable("psi")
    balance = ChargeBalance(
        SEI,
        shell,
        psi,
        closure.conductivity(y),
        boundary_potentials={"left": pybamm.Scalar(0)},
        boundary_currents={"right": pybamm.Scalar(j_out)},
        resistive=resistive,
    )
    model = pybamm.BaseModel()
    model.rhs = {y: pybamm.Scalar(0)}
    model.algebraic = {psi: balance.algebraic}
    gradient = (pybamm.Scalar(y_out - y_in), "Neumann")
    model.boundary_conditions = {
        y: {"left": gradient, "right": gradient},
        psi: balance.boundary_conditions,
    }
    model.initial_conditions = {y: y_exact(shell.xi), psi: pybamm.Scalar(0)}
    model.variables = {
        "Outer potential [V]": pybamm.boundary_value(psi, "right"),
        "Current [A.m-2]": balance.current,
    }
    discretise(model, shell, n_points)
    solution = solve(model, 1.0, 2)
    through = solution["Current [A.m-2]"](t=1.0, x=0.5)
    assert through == pytest.approx(j_out * (outer / (ZETA + L_0 / 2)) ** 2, rel=1e-8)
    return abs(solution["Outer potential [V]"].entries[-1] / exact - 1)


def test_resistive_balance_is_better_where_the_conductivity_falls_to_an_end():
    """Both forms carry the current that is given. Where the layer is nearly
    empty at its inner face, extrapolating the resistivity to the face gives
    the potential across it several times more closely than extrapolating the
    conductivity; where the layer is evenly filled the two agree."""
    for n_points in (10, 40):
        plain = ohmic_drop_error(False, n_points)
        resistive = ohmic_drop_error(True, n_points)
        assert resistive < 0.2 * plain
    assert plain > 0.05  # still 6% off on 40 cells
    assert resistive < 0.01
    for form in (False, True):
        assert ohmic_drop_error(form, 10, depleted=False) < 1e-2
