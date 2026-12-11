"""Step 11: a balance whose storage changes in time, as that of an electrolyte
whose pore is being filled."""

import numpy as np
import pybamm
import pytest

from homogenised_sei.constitutive import SolvationMixture, occupancy
from homogenised_sei.geometry import Domain
from homogenised_sei.species import Balance, Conservation, Exchange
from homogenised_sei.species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE

L = 1e-4  # [m]
D = 1e-10  # [m2.s-1]
C_TOT = 1.6e4  # [mol.m-3]
EPS_0 = 0.4
Y_0 = 0.06
T_END = 400.0  # [s]


def closing_pore(rate, y_init=Y_0, production=0.0, n_points=40):
    """Salt in a closed slab whose porosity falls at ``rate(x)`` [s-1], with a
    uniform ``production`` of salt [mol.m-3.s-1]."""
    domain = Domain("separator")
    mixing = SolvationMixture(kappa=4.0)
    y = occupancy("y", mixing, domain)
    x = domain.spatial_variable
    # the porosity is a state, as it is when a layer grows into the pore
    eps = domain.variable("Porosity")
    eps_rate = -rate(x)

    conservation = Conservation()
    conservation.add(
        Balance(
            ELECTROLYTE,
            domain,
            y,
            gradient_coefficient=D * C_TOT * mixing.Gamma(y),
            site_concentration=C_TOT,
            volume_fraction=eps,
            volume_fraction_rate=eps_rate,
            exchanges=[Exchange(pybamm.Scalar(-production), 1.0)],
        )
    )
    model = pybamm.BaseModel()
    model.rhs = {**conservation.rhs, eps: eps_rate}
    model.boundary_conditions = conservation.boundary_conditions
    model.initial_conditions = {
        y: y_init(x) if callable(y_init) else pybamm.Scalar(y_init),
        eps: pybamm.Scalar(EPS_0),
    }
    model.variables = {
        "y": y,
        "x": x,
        "Porosity": eps,
        "Total lithium [mol.m-2]": conservation.total(ELECTROLYTE),
    }
    mesh = pybamm.Mesh(
        pybamm.Geometry(domain.geometry(0, L)),
        {domain.name: pybamm.Uniform1DSubMesh},
        {domain.spatial_variable: n_points},
    )
    pybamm.Discretisation(mesh, {domain.name: pybamm.FiniteVolume()}).process_model(
        model
    )
    solver = pybamm.IDAKLUSolver(rtol=1e-10, atol=1e-12)
    return solver.solve(model, [0, T_END], t_interp=np.linspace(0, T_END, 9))


def uniform(field, values):
    """The field has the given values in time at every point."""
    np.testing.assert_allclose(field, np.broadcast_to(values, field.shape), rtol=1e-8)


def test_salt_concentrates_as_a_uniform_pore_closes():
    """Nothing enters or leaves, so eps y stays put: y = y0 eps0 / eps."""
    rate = 4e-4  # [s-1]
    solution = closing_pore(lambda x: rate + 0 * x)
    eps = EPS_0 - rate * solution.t
    uniform(solution["Porosity"].entries, eps)
    exact = Y_0 * EPS_0 / eps
    uniform(solution["y"].entries, exact)
    assert solution["y"].entries[0, -1] > 1.5 * Y_0


def test_matches_the_balance_of_the_paper_with_its_displaced_salt():
    """full_system_sei, eq:elyte_mass: with a production r and a porosity
    falling at V r, eps dc/dt = r (1 - V c). Uniform in space, it integrates to
    c = (eps0 c0 + r t) / (eps0 + V r t), with r < 0 when the layer grows."""
    r = -0.5  # [mol.m-3.s-1]
    V = 1.2e-4  # [m3.mol-1]
    solution = closing_pore(lambda x: -V * r + 0 * x, production=r)
    t = solution.t
    c = (EPS_0 * C_TOT * Y_0 + r * t) / (EPS_0 + V * r * t)
    uniform(C_TOT * solution["y"].entries, c)


@pytest.mark.parametrize("n_points", [10, 40])
def test_lithium_is_conserved_while_the_pore_closes_unevenly(n_points):
    """The pore closes faster on the left, which drives salt to the right; the
    total does not change, on any mesh."""
    solution = closing_pore(
        lambda x: 6e-4 * (1 - x / L),
        y_init=lambda x: Y_0 * (1 + 0.3 * np.cos(np.pi * x / L)),
        n_points=n_points,
    )
    total = solution["Total lithium [mol.m-2]"].entries
    np.testing.assert_allclose(total, total[0], rtol=1e-9)
    eps, y = solution["Porosity"].entries, solution["y"].entries
    assert np.ptp(eps[:, -1]) > 0.1  # the porosity has become uneven ...
    assert np.ptp(y[:, -1]) > 1e-4  # ... and so has the salt


def test_without_the_rate_a_changing_porosity_loses_lithium():
    """The term y d(eps)/dt is what conserves: this is why the rate is asked
    for."""
    domain = Domain("separator")
    y = domain.variable("y")
    eps = domain.variable("Porosity")
    common = {
        "gradient_coefficient": D * C_TOT,
        "site_concentration": C_TOT,
        "volume_fraction": eps,
    }
    with_rate = Balance(
        ELECTROLYTE, domain, y, volume_fraction_rate=pybamm.Scalar(-4e-4), **common
    )
    without = Balance(ELECTROLYTE, domain, y, **common)
    assert with_rate.rhs != without.rhs
    assert with_rate.rhs == (
        without.source
        + 0.0
        - pybamm.div(without.flux)
        - y * (pybamm.Scalar(-4e-4) * C_TOT)
    ) / (eps * C_TOT)


def test_rate_is_for_macroscale_balances():
    particle = Domain.particle("negative particle", "r_n")
    with pytest.raises(ValueError, match="volume_fraction_rate is for macroscale"):
        Balance(
            ACTIVE_MATERIAL,
            particle,
            particle.variable("y"),
            gradient_coefficient=1e-10,
            site_concentration=3e4,
            volume_fraction_rate=1e-4,
        )
