"""Step 11: a reaction that makes an immobile product moves the outer face of
a layer, which takes volume from the pore and binds lithium."""

import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import SolvationMixture, closure_event, occupancy
from homogenised_sei.constitutive.thermodynamics import F
from homogenised_sei.geometry import Domain, Shell
from homogenised_sei.reactions import Reaction
from homogenised_sei.reactions.sei2 import FORMATION, ION_TRANSFER
from homogenised_sei.species import Balance, Conservation, Deposit, Exchange
from homogenised_sei.species.sei2 import (
    ELECTROLYTE,
    ELECTRON,
    LITHIUM_ION,
    SEI,
    SEI_PRODUCT,
    SOLVENT,
)

ZETA = 1e-6  # particle radius [m]
EPS_S = 0.5  # volume fraction of the particles
AREA = 3 * EPS_S / ZETA  # [m-1]
L_0 = 5e-9  # [m]
EPS_0 = 0.3
C_TOT = 1.6e4  # [mol.m-3]
D = 1e-10  # [m2.s-1]
WIDTH = 1e-4  # [m]
Y_0 = 0.06

# Reactions ----------------------------------------------------------------------


def test_formation_makes_product_at_the_rate_it_takes_lithium():
    j = -3.0  # cathodic: formation runs
    assert FORMATION.rate(j) == pytest.approx(3.0 / F)
    made = FORMATION.production(SEI_PRODUCT, SEI, j)
    assert made == pytest.approx(3.0 / F)
    assert made == pytest.approx(FORMATION.outward_flux(ELECTROLYTE, j))
    assert FORMATION.production(SOLVENT, ELECTROLYTE, j) == pytest.approx(-made)


def test_production_does_not_depend_on_the_direction_of_writing():
    backwards = Reaction.from_sides(
        "dissolution",
        left=[(SEI_PRODUCT, SEI)],
        right=[(LITHIUM_ION, ELECTROLYTE), (SOLVENT, ELECTROLYTE), (ELECTRON, SEI)],
        current=(SEI, ELECTROLYTE),
    )
    j = -3.0
    assert backwards.rate(j) == pytest.approx(-FORMATION.rate(j))
    assert backwards.production(SEI_PRODUCT, SEI, j) == pytest.approx(
        FORMATION.production(SEI_PRODUCT, SEI, j)
    )


def test_production_of_a_species_that_is_not_in_the_reaction():
    with pytest.raises(ValueError, match="has no 'SEI product'"):
        ION_TRANSFER.production(SEI_PRODUCT, SEI, 1.0)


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


# The product ----------------------------------------------------------------------


def test_deposit():
    deposit = Deposit(SEI, SEI_PRODUCT, molar_volume=5e-5, lithium_content=2.0)
    assert deposit.thickness_rate(4e-8) == pytest.approx(2e-12)
    shell = shell_of(L_0)
    assert deposit.density(shell) == pytest.approx(2 * shell.volume_fraction / 5e-5)
    with pytest.raises(ValueError, match="no macroscale domain"):
        deposit.amount(shell)


def test_bound_lithium_follows_the_production():
    """d(density)/dt is the outer area times the production times the lithium
    in the product."""
    deposit = Deposit(SEI, SEI_PRODUCT, molar_volume=5e-5, lithium_content=2.0)
    production, step = 4e-8, 1e-3
    rate = deposit.thickness_rate(production)
    shell = shell_of(L_0, rate)
    after, before = shell_of(L_0 + rate * step), shell_of(L_0 - rate * step)
    derivative = (deposit.density(after) - deposit.density(before)) / (2 * step)
    assert derivative == pytest.approx(
        2.0 * shell.outer_specific_area * production, rel=1e-6
    )


def test_deposit_is_an_immobile_species_of_its_phase():
    with pytest.raises(ValueError, match="is not a species"):
        Deposit(ELECTROLYTE, SEI_PRODUCT, 5e-5)
    with pytest.raises(ValueError, match="shares the occupancy"):
        Deposit(SEI, LITHIUM_ION, 5e-5)


def test_a_phase_has_one_deposit_per_shell():
    deposit = Deposit(SEI, SEI_PRODUCT, 5e-5)
    conservation, shell = Conservation(), shell_of(L_0)
    conservation.add_deposit(deposit, shell)
    with pytest.raises(ValueError, match="already has a deposit"):
        conservation.add_deposit(deposit, shell)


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
    on its particles, faster towards the right. The formation current density
    is j = -F k y_e (1 + x / width) on the outer faces."""
    electrode = Domain("negative electrode", "x_n")
    mixing = SolvationMixture(kappa=4.0)
    y = occupancy("y", mixing, electrode)
    thickness = electrode.variable("Thickness [m]")
    x = electrode.spatial_variable

    j = -F * rate_constant * y * (1 + x / WIDTH)
    deposit = Deposit(SEI, SEI_PRODUCT, molar_volume)
    shell = Shell(
        Shell.coordinate_domain("negative particle layer", "xi", parent=electrode),
        ZETA,
        thickness,
        thickness_rate=deposit.thickness_rate(
            FORMATION.production(SEI_PRODUCT, SEI, j)
        ),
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
            exchanges=[
                Exchange(
                    FORMATION.outward_flux(ELECTROLYTE, j), shell.outer_specific_area
                )
            ],
        )
    )
    conservation.add_deposit(deposit, shell)

    model = pybamm.BaseModel()
    model.rhs = {**conservation.rhs, thickness: shell.thickness_rate}
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions = {y: pybamm.Scalar(Y_0), thickness: pybamm.Scalar(L_0)}
    model.events = [closure_event("Pore closure", porosity, margin)]
    model.variables = {
        "y": y,
        "Thickness [m]": thickness,
        "Porosity": porosity,
        "Electrolyte lithium [mol.m-2]": conservation.total(ELECTROLYTE),
        "Bound lithium [mol.m-2]": conservation.total(SEI),
        "Total lithium [mol.m-2]": conservation.total(ELECTROLYTE, SEI),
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
