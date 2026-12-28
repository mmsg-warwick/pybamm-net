"""A reaction that makes an immobile product moves the outer face of a layer,
which takes volume from the pore and binds lithium."""

import numpy as np
import pybamm
import pytest

from pybamm_net.constitutive import SolvationMixture, closure_event, occupancy
from pybamm_net.geometry import Domain, Shell
from pybamm_net.species import Balance, Conservation, Exchange

ELECTROLYTE = "electrolyte"

ZETA = 1e-6  # particle radius [m]
EPS_S = 0.5  # volume fraction of the particles
AREA = 3 * EPS_S / ZETA  # [m-1]
L_0 = 5e-9  # [m]
EPS_0 = 0.3
C_TOT = 1.6e4  # [mol.m-3]
D = 1e-10  # [m2.s-1]
WIDTH = 1e-4  # [m]
Y_0 = 0.06

# Geometry -----------------------------------------------------------------------


def shell_of(thickness, rate=0.0, area=AREA):
    domain = Shell.coordinate_domain("layer", "xi")
    return Shell(domain, ZETA, thickness, thickness_rate=rate, specific_area=area)


def test_volume_fraction_of_the_layers():
    shell = shell_of(L_0)
    # the particles and their layers together are spheres of radius zeta + L
    assert EPS_S + shell.volume_fraction == pytest.approx(EPS_S * (1 + L_0 / ZETA) ** 3)
    assert shell.outer_specific_area == pytest.approx(AREA * (1 + L_0 / ZETA) ** 2)
    assert shell.volume_fraction_gained(L_0) == pytest.approx(0, abs=1e-15)
    thicker = shell_of(3 * L_0)
    assert thicker.volume_fraction_gained(L_0) == pytest.approx(
        thicker.volume_fraction - shell.volume_fraction
    )


def test_volume_fraction_rate_is_the_derivative():
    rate, step = 2e-12, 1e-3
    shell = shell_of(L_0, rate)
    after, before = shell_of(L_0 + rate * step), shell_of(L_0 - rate * step)
    derivative = (after.volume_fraction - before.volume_fraction) / (2 * step)
    assert shell.volume_fraction_rate == pytest.approx(derivative, rel=1e-6)


def test_quantities_per_volume_need_the_specific_area():
    shell = shell_of(L_0, area=None)
    for name in ("outer_specific_area", "volume_fraction", "volume_fraction_rate"):
        with pytest.raises(ValueError, match="needs a specific_area"):
            getattr(shell, name)


# The event ------------------------------------------------------------------------


def test_closure_event():
    eps = pybamm.StateVector(slice(0, 2))
    event = closure_event("Pore closure", eps, margin=0.01)
    assert event.name == "Pore closure"
    assert event.expression.evaluate(y=np.array([0.3, 0.05])) == pytest.approx(0.04)
    with pytest.raises(ValueError, match="margin must be"):
        closure_event("Pore closure", eps, margin=0.0)


# Layers that grow out of the electrolyte ----------------------------------------------


def growing_layers(molar_volume, rate_constant, t_end, n_points=20, margin=1e-3):
    """An electrode with closed ends whose electrolyte is turned into layers
    on its particles, faster towards the right: on the outer faces the product
    is made at the rate k y_e (1 + x / width), from a lithium ion each time,
    and each mole of it takes up ``molar_volume``."""
    electrode = Domain("negative electrode", "x_n")
    mixing = SolvationMixture(kappa=4.0)
    y = occupancy("y", mixing, electrode)
    thickness = electrode.variable("Thickness [m]")
    x = electrode.spatial_variable

    production = rate_constant * y * (1 + x / WIDTH)
    shell = Shell(
        Shell.coordinate_domain("negative particle layer", "xi", parent=electrode),
        ZETA,
        thickness,
        thickness_rate=molar_volume * production,
        specific_area=AREA,
    )
    porosity = EPS_0 - shell.volume_fraction_gained(L_0)

    conservation = Conservation()
    conservation.add(
        Balance(
            ELECTROLYTE,
            electrode,
            y,
            gradient_coefficient=D * C_TOT * mixing.Gamma(y),
            site_concentration=C_TOT,
            volume_fraction=porosity,
            volume_fraction_rate=-shell.volume_fraction_rate,
            exchanges=[Exchange(production, shell.outer_specific_area)],
        )
    )
    in_electrolyte = conservation.total(ELECTROLYTE)
    bound = pybamm.Integral(shell.volume_fraction / molar_volume, x)

    model = pybamm.BaseModel()
    model.rhs = {**conservation.rhs, thickness: shell.thickness_rate}
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions = {y: pybamm.Scalar(Y_0), thickness: pybamm.Scalar(L_0)}
    model.events = [closure_event("Pore closure", porosity, margin)]
    model.variables = {
        "y": y,
        "Thickness [m]": thickness,
        "Porosity": porosity,
        "Electrolyte lithium [mol.m-2]": in_electrolyte,
        "Bound lithium [mol.m-2]": bound,
        "Total lithium [mol.m-2]": in_electrolyte + bound,
    }
    mesh = pybamm.Mesh(
        pybamm.Geometry(electrode.geometry(0, WIDTH)),
        {electrode.name: pybamm.Uniform1DSubMesh},
        {x: n_points},
    )
    pybamm.Discretisation(mesh, {electrode.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
    return solver.solve(model, [0, t_end], t_interp=np.linspace(0, t_end, 21))


@pytest.mark.parametrize("n_points", [10, 40])
def test_lithium_moves_from_the_electrolyte_into_the_layers(n_points):
    solution = growing_layers(5e-5, 2e-5, 400.0, n_points=n_points)
    assert solution.termination == "final time"
    electrolyte = solution["Electrolyte lithium [mol.m-2]"].entries
    bound = solution["Bound lithium [mol.m-2]"].entries
    total = solution["Total lithium [mol.m-2]"].entries
    # a good part of the salt is used, and all of it is in the layers
    assert electrolyte[-1] < 0.6 * electrolyte[0]
    assert bound[-1] - bound[0] == pytest.approx(
        electrolyte[0] - electrolyte[-1], rel=1e-7
    )
    assert total == pytest.approx(total[0], rel=1e-8)
    # the layers grow more where the reaction is faster
    thickness = solution["Thickness [m]"].entries[:, -1]
    assert np.all(np.diff(thickness) > 0)
    assert thickness[0] > L_0


def test_porosity_is_what_the_layers_leave():
    solution = growing_layers(5e-5, 2e-5, 400.0)
    thickness = solution["Thickness [m]"].entries
    expected = EPS_0 - EPS_S * ((1 + thickness / ZETA) ** 3 - (1 + L_0 / ZETA) ** 3)
    assert solution["Porosity"].entries == pytest.approx(expected, rel=1e-12)
    assert np.all(solution["Porosity"].entries[:, -1] < EPS_0)


def test_a_closing_pore_stops_the_simulation():
    """With a product that takes much more room the pore closes: the event
    fires at the margin, before the balance divides by zero."""
    margin = 0.01
    solution = growing_layers(4e-3, 2e-5, 4000.0, margin=margin)
    assert solution.termination == "event: Pore closure"
    porosity = solution["Porosity"].entries[:, -1]
    assert porosity.min() == pytest.approx(margin, abs=1e-6)
    total = solution["Total lithium [mol.m-2]"].entries
    assert total == pytest.approx(total[0], rel=1e-8)
