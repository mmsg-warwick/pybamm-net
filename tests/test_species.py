import pybamm
import pytest

from homogenised_sei.geometry import Domain, Scale
from homogenised_sei.species import Balance, Conservation, Phase, Species
from homogenised_sei.species.sei2 import (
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
    assert domain.geometry(0, 2e-5) == {"separator": {"x": {"min": 0, "max": 2e-5}}}


# Balances -----------------------------------------------------------------------


def balance(domain=None, **kwargs):
    domain = domain or Domain("separator")
    y = pybamm.Variable("y", domain=[domain.name])
    defaults = {"flux": -2.0 * pybamm.grad(y), "site_concentration": 1e3}
    return Balance(ELECTROLYTE, domain, y, **(defaults | kwargs))


def test_balance_rhs():
    b = balance(volume_fraction=0.4, source=pybamm.Scalar(7.0))
    expected = (pybamm.Scalar(7.0) - pybamm.div(b.flux)) / (0.4 * 1e3)
    assert b.rhs == expected
    assert b.storage == pytest.approx(400.0)


def test_balance_amount_is_integral_over_domain():
    b = balance(volume_fraction=0.4)
    assert isinstance(b.amount, pybamm.Integral)
    assert b.amount.integration_variable[0].domain == ["separator"]


def test_conservation_stores_per_phase_and_domain():
    separator, electrode = Domain("separator"), Domain("negative electrode")
    conservation = Conservation()
    b_s = conservation.add(balance(separator))
    b_n = conservation.add(
        balance(electrode, boundary_conditions={"left": (0, "Neumann")})
    )
    assert len(conservation) == 2
    assert conservation[ELECTROLYTE, separator] is b_s
    assert conservation[ELECTROLYTE, electrode] is b_n
    assert conservation.rhs == {b_s.occupancy: b_s.rhs, b_n.occupancy: b_n.rhs}
    assert conservation.boundary_conditions == {b_n.occupancy: {"left": (0, "Neumann")}}
    assert conservation.total(ELECTROLYTE) == b_s.amount + b_n.amount


def test_conservation_rejects_a_second_balance():
    conservation = Conservation()
    conservation.add(balance())
    with pytest.raises(ValueError, match="already has a balance in domain"):
        conservation.add(balance())


def test_conservation_total_needs_a_balance():
    with pytest.raises(KeyError, match="No balance has been declared"):
        Conservation().total(SEI)
