"""The definition of a model as data: regions, species, phases, reactions."""

import ast
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import pybamm_net as net
from pybamm_net.definition import Constituent, Equation, Side
from pybamm_net.reactions import sei2 as old

# The phases of the paper, with every species declared.
PARTICLES, PORES, LAYER = (
    net.Region("negative particles"),
    net.Region("pores"),
    net.Region("SEI"),
)
LATTICE = net.Species("lattice", charge=1)
LI = net.Species("Li")
E = net.Species("e-", charge=-1)
SOLVENT = net.Species("solvent")
LI_ION = net.Species("Li+", charge=1)
ANION = net.Species("anion", charge=-1)
PRODUCT = net.Species("SEI product")

GRAPHITE = net.Phase("active material", PARTICLES, [LATTICE, LI, E])
ELECTROLYTE = net.Phase("electrolyte", PORES, [SOLVENT, LI_ION, ANION])
SEI = net.Phase("SEI", LAYER, [PRODUCT, LI_ION, E])

# The five reactions of the paper, in their anodic direction.
INTERCALATION = net.Reaction(
    "intercalation", GRAPHITE[LI] >> ELECTROLYTE[LI_ION] + GRAPHITE[E]
)
SEI_INTERCALATION = net.Reaction(
    "SEI intercalation", GRAPHITE[LI] >> SEI[LI_ION] + GRAPHITE[E]
)
ELECTRON_TRANSFER = net.Reaction("electron transfer", SEI[E] >> GRAPHITE[E])
ION_TRANSFER = net.Reaction("ion transfer", SEI[LI_ION] >> ELECTROLYTE[LI_ION])
FORMATION = net.Reaction(
    "formation",
    SEI[PRODUCT] >> ELECTROLYTE[LI_ION] + ELECTROLYTE[SOLVENT] + SEI[E],
)


# Species and phases -------------------------------------------------------------


def test_species_charge_must_be_an_integer():
    assert net.Species("Li").charge == 0
    for charge in (1.0, "+", True):
        with pytest.raises(TypeError, match="must be an integer"):
            net.Species("Li+", charge=charge)


def test_phase_holds_its_species():
    assert GRAPHITE.region is PARTICLES
    assert GRAPHITE.species == (LATTICE, LI, E)
    assert LI in GRAPHITE
    assert LI_ION not in GRAPHITE
    assert [str(c) for c in GRAPHITE.constituents] == [
        "lattice|active material",
        "Li|active material",
        "e-|active material",
    ]


def test_phase_checks_its_declaration():
    with pytest.raises(TypeError, match="needs a Region"):
        net.Phase("p", "pores", [LI])
    with pytest.raises(TypeError, match="needs Species"):
        net.Phase("p", PORES, ["Li"])
    with pytest.raises(ValueError, match="has no species"):
        net.Phase("p", PORES, [])
    with pytest.raises(ValueError, match="declares a species twice"):
        net.Phase("p", PORES, [LI, net.Species("Li", charge=1)])


def test_phase_assumes_nothing_about_charge():
    # Electroneutrality is a law of the phase, not part of its declaration.
    net.Phase("space charge", LAYER, [LI_ION])


def test_species_in_a_phase():
    li = GRAPHITE[LI]
    assert isinstance(li, Constituent)
    assert (li.species, li.phase, li.charge) == (LI, GRAPHITE, 0)
    assert GRAPHITE["Li"] == li
    assert ELECTROLYTE[LI_ION] != SEI[LI_ION]
    with pytest.raises(KeyError, match="'anion' is not a species of phase 'SEI'"):
        SEI[ANION]
    with pytest.raises(KeyError, match="'Li2' is not a species"):
        GRAPHITE["Li2"]
    with pytest.raises(ValueError, match="is not a species of phase"):
        Constituent(ANION, SEI)


def test_declarations_are_keys():
    # Laws are given per phase and per reaction, in a dictionary.
    laws = {GRAPHITE: "a", GRAPHITE[LI]: "b", INTERCALATION: "c", PARTICLES: "d"}
    same = net.Phase("active material", PARTICLES, [LATTICE, LI, E])
    assert laws[same] == "a"
    assert laws[same[LI]] == "b"


# Equations ----------------------------------------------------------------------


def test_sides_of_an_equation():
    side = 2 * SEI[E] + ELECTROLYTE[LI_ION]
    assert isinstance(side, Side)
    assert side.terms == ((SEI[E], 2), (ELECTROLYTE[LI_ION], 1))
    assert SEI[E] * 2 == 2 * SEI[E]
    assert 2 * (SEI[E] + SEI[LI_ION]) == 2 * SEI[E] + 2 * SEI[LI_ION]
    # written twice, counted once
    assert SEI[E] + SEI[E] == 2 * SEI[E]
    assert str(Fraction(1, 2) * SEI[E] + SEI[LI_ION]) == "1/2 e-|SEI + Li+|SEI"
    assert (Fraction(4, 2) * SEI[E]).terms == ((SEI[E], 2),)


def test_equation():
    equation = GRAPHITE[LI] >> ELECTROLYTE[LI_ION] + GRAPHITE[E]
    assert isinstance(equation, Equation)
    assert equation.left == Side(((GRAPHITE[LI], 1),))
    assert str(equation) == (
        "Li|active material >> Li+|electrolyte + e-|active material"
    )
    assert isinstance(2 * SEI[E] + SEI[LI_ION] >> SEI[PRODUCT], Equation)


def test_coefficients_are_positive_and_exact():
    with pytest.raises(TypeError, match=r"integer or a fractions\.Fraction"):
        0.5 * SEI[E]
    with pytest.raises(TypeError, match=r"integer or a fractions\.Fraction"):
        True * SEI[E]
    for coefficient in (0, -1, Fraction(-1, 2)):
        with pytest.raises(ValueError, match="other side of the equation"):
            coefficient * SEI[E]


def test_what_is_not_an_equation():
    with pytest.raises(TypeError):
        SEI[E] + 1
    with pytest.raises(TypeError):
        SEI[E] * SEI[LI_ION]
    with pytest.raises(TypeError):
        SEI[E] >> "e-"
    with pytest.raises(TypeError):
        SEI[E] >> GRAPHITE[E] >> SEI[E]


# Reactions ----------------------------------------------------------------------


def test_reaction_stoichiometry():
    assert INTERCALATION.stoichiometry == {
        GRAPHITE[LI]: -1,
        ELECTROLYTE[LI_ION]: 1,
        GRAPHITE[E]: 1,
    }
    assert INTERCALATION.coefficient(GRAPHITE[LI]) == -1
    assert INTERCALATION.coefficient(GRAPHITE[LATTICE]) == 0
    assert str(INTERCALATION) == (
        "intercalation: Li|active material >> Li+|electrolyte + e-|active material"
    )
    double = net.Reaction("double", 2 * GRAPHITE[LI] >> 2 * SEI[LI_ION] + 2 * SEI[E])
    assert double.coefficient(SEI[E]) == 2


@pytest.mark.parametrize(
    ("new", "before"),
    [
        (INTERCALATION, old.INTERCALATION),
        (SEI_INTERCALATION, old.SEI_INTERCALATION),
        (ELECTRON_TRANSFER, old.ELECTRON_TRANSFER),
        (ION_TRANSFER, old.ION_TRANSFER),
        (FORMATION, old.FORMATION),
    ],
)
def test_reactions_of_the_paper(new, before):
    """Each reaction is the one declared before the redesign, in the direction
    in which a positive (anodic) current density runs it. Before, electron
    transfer alone was written in that direction."""
    direction = 1 if before.rate(1.0) > 0 else -1
    assert (direction == 1) == (new is ELECTRON_TRANSFER)
    written_before = {
        (species.name, phase.name): direction * nu
        for species, phase, nu in before.stoichiometry
    }
    assert {
        (c.species.name, c.phase.name): nu for c, nu in new.stoichiometry.items()
    } == written_before
    # Anodic: the phase on the side of the active material loses the charge
    # that the one on the side of the electrolyte gains.
    inner, outer = before.current
    phases = {phase.name: phase for phase in new.phases}
    assert new.charge_into(phases[outer.name]) == 1
    assert new.charge_into(phases[inner.name]) == -1


def test_reaction_phases_and_regions():
    assert INTERCALATION.phases == (GRAPHITE, ELECTROLYTE)
    assert FORMATION.phases == (SEI, ELECTROLYTE)
    assert FORMATION.regions == (LAYER, PORES)
    within = net.Reaction(
        "pairing", ELECTROLYTE[LI_ION] + ELECTROLYTE[ANION] >> ELECTROLYTE[SOLVENT]
    )
    assert within.regions == (PORES,)
    with pytest.raises(ValueError, match="no species of phase 'SEI'"):
        INTERCALATION.charge_into(SEI)


def test_charge_within_a_phase_may_be_none():
    # A neutral species crossing an interface moves no charge.
    crossing = net.Reaction("crossing", GRAPHITE[LI] >> ELECTROLYTE[SOLVENT])
    assert crossing.charge_into(GRAPHITE) == crossing.charge_into(ELECTROLYTE) == 0


def test_reaction_must_conserve_charge():
    with pytest.raises(ValueError, match=r"does not conserve charge.*\+1 more"):
        net.Reaction("r", GRAPHITE[LI] >> ELECTROLYTE[LI_ION])
    with pytest.raises(ValueError, match=r"does not conserve charge.*-2 more"):
        net.Reaction("r", GRAPHITE[LI] >> 2 * GRAPHITE[E])
    half = net.Reaction(
        "half",
        Fraction(1, 2) * GRAPHITE[LI]
        >> Fraction(1, 2) * SEI[LI_ION] + Fraction(1, 2) * GRAPHITE[E],
    )
    assert half.charge_into(SEI) == Fraction(1, 2)


def test_reaction_needs_an_equation():
    with pytest.raises(TypeError, match="left >> right"):
        net.Reaction("r", GRAPHITE[LI] + GRAPHITE[E])
    with pytest.raises(ValueError, match=r"Li\|active material on both sides"):
        net.Reaction("r", GRAPHITE[LI] + SEI[E] >> GRAPHITE[LI] + GRAPHITE[E])


# The formulation does not depend on the backend ---------------------------------


def test_formulation_does_not_use_pybamm():
    """The definition and the representations are the formulation of a model.
    They import the standard library and each other, and nothing else, so that
    another backend could take them as they are."""
    package = Path(net.__file__).parent
    sources = [*(package / "definition").glob("*.py"), package / "representation.py"]
    assert len(sources) > 5
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                # level 1 is this package of the formulation; from
                # representation.py, level 1 is the library, so only .definition
                inside = node.level == 1 and (
                    source.parent.name == "definition" or node.module == "definition"
                )
                modules = [] if inside else [f"{'.' * node.level}{node.module}"]
            else:
                continue
            for module in modules:
                assert module.split(".")[0] in sys.stdlib_module_names, (
                    f"{source.name} imports {module}"
                )
