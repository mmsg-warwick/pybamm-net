import pybamm
import pytest

from pybamm_net.geometry import Domain, Scale, sphere_specific_area
from pybamm_net.species import (
    Balance,
    ChargeBalance,
    Conservation,
    Exchange,
    Phase,
    PotentialBalance,
    Species,
    homogenise,
)
from pybamm_net.species.sei2 import (
    ACTIVE_MATERIAL,
    ANION,
    ELECTROLYTE,
    ELECTRON,
    LITHIUM_ION,
    SEI,
    SOLVENT,
)

# Declarations -------------------------------------------------------------------


def test_sei2_table_1():
    assert [s.name for s in ELECTROLYTE.reduced] == ["Li+", "anion"]
    assert [s.name for s in SEI.reduced] == ["Li+", "e-"]
    assert [s.name for s in ACTIVE_MATERIAL.reduced] == ["Li"]
    # z of Eq. (5): zero in the active material
    assert ACTIVE_MATERIAL.charge_number == 0
    assert ELECTROLYTE.charge_number == SEI.charge_number == 1
    assert ELECTROLYTE.scale is Scale.MACRO
    assert ACTIVE_MATERIAL.scale is SEI.scale is Scale.MICRO


def test_phase_must_be_electroneutral():
    with pytest.raises(ValueError, match=r"not electroneutral.*\+1"):
        Phase("electrolyte", (SOLVENT, LITHIUM_ION, ANION), mobile=LITHIUM_ION)
    with pytest.raises(ValueError, match=r"not electroneutral.*-1"):
        Phase(
            "electrolyte",
            (LITHIUM_ION, ANION, ELECTRON),
            mobile=LITHIUM_ION,
            neutralised_by=(ANION, ELECTRON),
        )


def test_phase_species_must_be_declared():
    with pytest.raises(ValueError, match="'anion' is not a species"):
        Phase("p", (SOLVENT, LITHIUM_ION), LITHIUM_ION, neutralised_by=(ANION,))
    with pytest.raises(ValueError, match="'Li\\+' is not a species"):
        Phase("p", (SOLVENT,), mobile=LITHIUM_ION)
    with pytest.raises(ValueError, match="declares a species twice"):
        Phase("p", (SOLVENT, Species("solvent", charge=1)), mobile=SOLVENT)
    with pytest.raises(ValueError, match="cannot neutralise itself"):
        Phase("p", (SOLVENT,), mobile=SOLVENT, neutralised_by=(SOLVENT,))


def test_phase_accepts_lists():
    phase = Phase("p", [SOLVENT, LITHIUM_ION, ANION], LITHIUM_ION, [ANION])
    assert phase == Phase("p", (SOLVENT, LITHIUM_ION, ANION), LITHIUM_ION, (ANION,))


# Domains ------------------------------------------------------------------------


def test_domain():
    domain = Domain("separator")
    assert domain.scale is Scale.MACRO
    x = domain.spatial_variable
    assert x.name == "x"
    assert x.domain == ["separator"]
    assert domain.geometry(0, 2e-5) == {"separator": {x: {"min": 0, "max": 2e-5}}}


def test_particle_domain():
    electrode = Domain("negative electrode", "x_n")
    particle = Domain.particle("negative particle", "r_n", parent=electrode)
    assert particle.scale is Scale.MICRO
    r = particle.spatial_variable
    assert r.coord_sys == "spherical polar"
    assert r.domains["secondary"] == ["negative electrode"]
    assert Domain.particle("negative particle").domains == {
        "primary": ["negative particle"]
    }
    with pytest.raises(ValueError, match="must be microscale"):
        Domain("separator", parent=electrode)


def test_union_domain():
    parts = [Domain("negative electrode", "x_n"), Domain("separator", "x_s")]
    union = Domain.union("cell", "x", *parts)
    assert union.names == ["negative electrode", "separator"]
    assert union.spatial_variable.domain == union.names
    with pytest.raises(ValueError, match="is a union"):
        union.geometry(0, 1)


def test_variable_on_a_union_is_a_concatenation():
    parts = [Domain("negative electrode", "x_n"), Domain("separator", "x_s")]
    y = Domain.union("cell", "x", *parts).variable("occupancy", bounds=(0, 1))
    assert y.name == "Occupancy"
    assert y.domain == ["negative electrode", "separator"]
    assert [child.name for child in y.children] == [
        "Negative electrode occupancy",
        "Separator occupancy",
    ]
    assert [child.domain for child in y.children] == [[n] for n in y.domain]
    assert Domain("separator").variable("phi").domain == ["separator"]


def test_piecewise_field_on_a_union():
    parts = [Domain("negative electrode", "x_n"), Domain("separator", "x_s")]
    union = Domain.union("cell", "x", *parts)
    j = pybamm.Variable("j", domain="negative electrode")
    field = union.piecewise(j, 0)
    assert field.domain == union.names
    assert field.children[0] == j
    assert field.children[1] == pybamm.PrimaryBroadcast(0, "separator")
    with pytest.raises(ValueError, match="Expected 2 values"):
        union.piecewise(j)


def test_sphere_specific_area():
    # 4 pi R^2 per sphere, eps / (4/3 pi R^3) spheres per unit volume
    assert sphere_specific_area(0.6, 5e-6) == pytest.approx(3 * 0.6 / 5e-6)


# Homogenisation rule ------------------------------------------------------------


def test_micro_exchange_is_a_boundary_flux():
    source, fluxes = homogenise(ACTIVE_MATERIAL, (Exchange(3.0), Exchange(0.5)))
    assert source == 0
    assert fluxes == {"right": 3.5}


def test_macro_exchange_is_a_source():
    exchanges = (Exchange(3.0, specific_area=100.0), Exchange(-1.0, 10.0))
    source, fluxes = homogenise(ELECTROLYTE, exchanges)
    assert source == pytest.approx(-290.0)
    assert fluxes == {}


def test_macro_exchange_needs_specific_area():
    with pytest.raises(ValueError, match="need a specific area"):
        homogenise(ELECTROLYTE, (Exchange(3.0),))


def test_exchange_side():
    assert homogenise(SEI, (Exchange(1.0, side="left"), Exchange(2.0))) == (
        0,
        {"left": 1.0, "right": 2.0},
    )
    with pytest.raises(ValueError, match="side must be one of"):
        Exchange(1.0, side="top")


# Balances -----------------------------------------------------------------------

SEPARATOR = Domain("separator")
PARTICLE = Domain.particle("negative particle")


def balance(phase=ELECTROLYTE, domain=SEPARATOR, **kwargs):
    y = pybamm.Variable("y", domains=domain.domains)
    defaults = {"gradient_coefficient": 2.0, "site_concentration": 1e3}
    return Balance(phase, domain, y, **(defaults | kwargs))


def test_macro_balance_rhs():
    b = balance(
        volume_fraction=0.4,
        source=pybamm.Scalar(7.0),
        exchanges=[Exchange(pybamm.Scalar(3.0), specific_area=100.0)],
    )
    assert b.flux == -2.0 * pybamm.grad(b.occupancy)
    source = pybamm.Scalar(7.0) + (0.0 - 100.0 * pybamm.Scalar(3.0))
    assert b.rhs == (source - pybamm.div(b.flux)) / (0.4 * 1e3)


def test_micro_balance_rhs_has_no_volume_fraction():
    b = balance(ACTIVE_MATERIAL, PARTICLE, volume_fraction=0.4)
    assert b.rhs == (0.0 + 0.0 - pybamm.div(b.flux)) / 1e3


def test_boundaries_are_closed_by_default():
    zero = (pybamm.Scalar(0), "Neumann")
    assert balance().boundary_conditions == {"left": zero, "right": zero}


def test_boundary_fluxes_follow_the_outward_normal():
    J = pybamm.Scalar(3.0)
    b = balance(boundary_fluxes={"left": J, "right": J})
    # N = -K dy/dx; N.n = J means dy/dx = +J/K on the left, -J/K on the right
    assert b.boundary_conditions == {
        "left": (J / 2.0, "Neumann"),
        "right": (-J / 2.0, "Neumann"),
    }


def test_micro_exchange_becomes_the_surface_condition():
    J = pybamm.Scalar(3.0)
    b = balance(ACTIVE_MATERIAL, PARTICLE, exchanges=[Exchange(J)])
    assert b.boundary_conditions["right"] == (-J / 2.0, "Neumann")
    assert b.boundary_conditions["left"] == (pybamm.Scalar(0), "Neumann")


def test_boundary_condition_extrapolates_the_coefficient():
    y = pybamm.Variable("y", domains=PARTICLE.domains)
    K = y * (1 - y)
    b = Balance(ACTIVE_MATERIAL, PARTICLE, y, K, 1e3, exchanges=[Exchange(3.0)])
    value, _ = b.boundary_conditions["right"]
    assert value == -3.0 / pybamm.BoundaryValue(K, "right")


def test_balance_checks():
    with pytest.raises(ValueError, match=r"macroscale but domain .* is microscale"):
        balance(ELECTROLYTE, PARTICLE)
    with pytest.raises(ValueError, match="boundary_fluxes has keys"):
        balance(boundary_fluxes={"top": 1.0})
    with pytest.raises(ValueError, match="given twice"):
        balance(
            ACTIVE_MATERIAL,
            PARTICLE,
            exchanges=[Exchange(1.0)],
            boundary_fluxes={"right": 1.0},
        )


def test_macro_density_and_amount():
    b = balance(volume_fraction=0.4)
    assert b.density == 0.4 * 1e3 * b.occupancy
    assert isinstance(b.amount, pybamm.Integral)
    assert b.amount.integration_variable[0].domain == ["separator"]


def test_micro_amount_integrates_over_the_parent():
    electrode = Domain("negative electrode", "x_n")
    particle = Domain.particle("negative particle", "r_n", parent=electrode)
    b = balance(ACTIVE_MATERIAL, particle, volume_fraction=0.6)
    assert b.density.domain == ["negative electrode"]
    assert b.amount.integration_variable[0].domain == ["negative electrode"]
    with pytest.raises(ValueError, match="no macroscale domain"):
        _ = balance(ACTIVE_MATERIAL, PARTICLE).amount


def test_conservation_stores_per_phase_and_domain():
    electrode = Domain("negative electrode", "x_n")
    conservation = Conservation()
    b_s = conservation.add(balance())
    b_n = conservation.add(balance(domain=electrode))
    assert len(conservation) == 2
    assert conservation[ELECTROLYTE, SEPARATOR] is b_s
    assert conservation[ELECTROLYTE, electrode] is b_n
    assert conservation.rhs == {b_s.occupancy: b_s.rhs, b_n.occupancy: b_n.rhs}
    assert conservation.boundary_conditions == {
        b_s.occupancy: b_s.boundary_conditions,
        b_n.occupancy: b_n.boundary_conditions,
    }
    assert conservation.total(ELECTROLYTE) == b_s.amount + b_n.amount
    assert conservation.total(ELECTROLYTE, SEI) == b_s.amount + b_n.amount


def test_conservation_rejects_a_second_balance():
    conservation = Conservation()
    conservation.add(balance())
    with pytest.raises(ValueError, match="already has a balance in domain"):
        conservation.add(balance())


def test_conservation_total_needs_a_balance():
    with pytest.raises(KeyError, match="No balance has been declared"):
        Conservation().total(SEI)


# Charge balances ----------------------------------------------------------------

ELECTRODE = Domain("negative electrode", "x_n")


def charge_balance(phase=ACTIVE_MATERIAL, domain=ELECTRODE, **kwargs):
    phi = pybamm.Variable("phi", domains=domain.domains)
    return ChargeBalance(phase, domain, phi, **({"conductivity": 5.0} | kwargs))


def test_current_scale_of_the_phases():
    # lithium stays in the particle, electrons cross the electrode
    assert ACTIVE_MATERIAL.scale is Scale.MICRO
    assert ACTIVE_MATERIAL.charge_scale is Scale.MACRO
    assert ELECTROLYTE.charge_scale is Scale.MACRO
    assert SEI.charge_scale is Scale.MICRO


def test_charge_exchange_follows_the_current_scale():
    exchanges = (Exchange(3.0, specific_area=100.0),)
    assert homogenise(ACTIVE_MATERIAL, exchanges, charge=True) == (-300.0, {})
    assert homogenise(ACTIVE_MATERIAL, exchanges) == (0, {"right": 3.0})


def test_charge_balance_residual():
    j = pybamm.Scalar(3.0)
    b = charge_balance(exchanges=[Exchange(j, specific_area=100.0)])
    assert b.current == -5.0 * pybamm.grad(b.potential)
    # div i = -a j
    assert b.algebraic == pybamm.div(b.current) - (0.0 - 100.0 * j)


def test_charge_balance_drift():
    drift = pybamm.PrimaryBroadcastToEdges(1.0, "negative electrode")
    b = charge_balance(drift=drift)
    assert b.current == -5.0 * pybamm.grad(b.potential) + drift


def test_charge_balance_boundary_conditions():
    i_app = pybamm.Scalar(20.0)
    insulated = (pybamm.Scalar(0), "Neumann")
    assert charge_balance().boundary_conditions == {
        "left": insulated,
        "right": insulated,
    }
    b = charge_balance(
        boundary_potentials={"left": pybamm.Scalar(0)},
        boundary_currents={"right": i_app},
    )
    # i = -sigma dphi/dx = i_app on the right
    assert b.boundary_conditions == {
        "left": (pybamm.Scalar(0), "Dirichlet"),
        "right": (-i_app / 5.0, "Neumann"),
    }


def test_charge_balance_checks():
    with pytest.raises(ValueError, match=r"current of phase .* is microscale"):
        charge_balance(SEI)
    with pytest.raises(ValueError, match="boundary_potentials has keys"):
        charge_balance(boundary_potentials={"top": 0.0})
    with pytest.raises(ValueError, match="more than one condition"):
        charge_balance(
            boundary_potentials={"left": 0.0}, boundary_currents={"left": 1.0}
        )


def test_conservation_stores_charge_balances():
    conservation = Conservation()
    b = conservation.add_charge(charge_balance())
    assert conservation.algebraic == {b.potential: b.algebraic}
    assert conservation.boundary_conditions == {b.potential: b.boundary_conditions}
    with pytest.raises(ValueError, match="already has a charge balance"):
        conservation.add_charge(charge_balance())


# A balance driven by a potential ------------------------------------------------


def potential_balance(**kwargs):
    y = pybamm.Variable("y", domains=PARTICLE.domains)
    mu = pybamm.Variable("mu", domains=PARTICLE.domains)
    defaults = {
        "phase": ACTIVE_MATERIAL,
        "domain": PARTICLE,
        "occupancy": y,
        "gradient_coefficient": y * (1 - y),
        "site_concentration": 1e3,
        "potential": mu,
        "potential_law": y**3 - pybamm.div(pybamm.grad(y)),
    }
    return PotentialBalance(**(defaults | kwargs))


def test_potential_balance_is_driven_by_the_gradient_of_the_potential():
    b = potential_balance()
    y, mu = b.occupancy, b.potential
    assert b.flux == -(y * (1 - y)) * pybamm.grad(mu)
    assert b.rhs == (0.0 - pybamm.div(b.flux)) / 1e3
    assert b.algebraic == mu - (y**3 - pybamm.div(pybamm.grad(y)))
    drift = pybamm.grad(y)
    assert potential_balance(drift=drift).flux == b.flux + drift


def test_potential_balance_imposes_the_flux_on_the_potential():
    J = pybamm.Scalar(3.0)
    b = potential_balance(exchanges=[Exchange(J)])
    M = b.gradient_coefficient
    # the flux is on the potential, with the mobility extrapolated to the surface
    assert b.potential_boundary_conditions == {
        "left": (pybamm.Scalar(0), "Neumann"),
        "right": (-J / pybamm.BoundaryValue(M, "right"), "Neumann"),
    }
    # and the occupancy has no gradient on either end
    assert b.boundary_conditions == {
        "left": (pybamm.Scalar(0), "Neumann"),
        "right": (pybamm.Scalar(0), "Neumann"),
    }


def test_potential_balance_in_a_conservation():
    conservation = Conservation()
    b = conservation.add(potential_balance(exchanges=[Exchange(3.0)]))
    assert conservation.rhs == {b.occupancy: b.rhs}
    assert conservation.algebraic == {b.potential: b.algebraic}
    assert conservation.boundary_conditions == {
        b.occupancy: b.boundary_conditions,
        b.potential: b.potential_boundary_conditions,
    }
    # it counts its lithium as any balance does
    assert (
        b.density == Balance(ACTIVE_MATERIAL, PARTICLE, b.occupancy, 1.0, 1e3).density
    )


def test_potential_balance_checks():
    with pytest.raises(TypeError, match="potential"):
        PotentialBalance(ACTIVE_MATERIAL, PARTICLE, pybamm.Variable("y"), 1.0, 1e3)
    y = pybamm.Variable("y", domain="negative electrode")
    with pytest.raises(ValueError, match="fixed domain"):
        potential_balance(
            phase=ELECTROLYTE,
            domain=Domain("negative electrode", "x_n"),
            occupancy=y,
            volume_fraction_rate=pybamm.Scalar(1),
        )
