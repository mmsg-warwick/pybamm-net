"""The definition of a model as data: species, phases, reactions, layers."""

import ast
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import pybamm_net as net
from pybamm_net.definition import Constituent, Equation, Side

# The phases of the paper, with every species declared.
LATTICE = net.Species("lattice", charge=1)
LI = net.Species("Li")
E = net.Species("e-", charge=-1)
SOLVENT = net.Species("solvent")
LI_ION = net.Species("Li+", charge=1)
ANION = net.Species("anion", charge=-1)
PRODUCT = net.Species("SEI product")

GRAPHITE = net.Phase("active material", [LATTICE, LI, E])
ELECTROLYTE = net.Phase("electrolyte", [SOLVENT, LI_ION, ANION])
SEI = net.Phase("SEI", [PRODUCT, LI_ION, E])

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
    assert GRAPHITE.species == (LATTICE, LI, E)
    assert LI in GRAPHITE
    assert LI_ION not in GRAPHITE
    assert [str(c) for c in GRAPHITE.constituents] == [
        "lattice|active material",
        "Li|active material",
        "e-|active material",
    ]


def test_phase_checks_its_declaration():
    with pytest.raises(TypeError, match="name of a Phase is a string"):
        net.Phase(GRAPHITE, [LI])
    with pytest.raises(TypeError, match="needs Species"):
        net.Phase("p", ["Li"])
    with pytest.raises(ValueError, match="has no species"):
        net.Phase("p", [])
    with pytest.raises(ValueError, match="declares a species twice"):
        net.Phase("p", [LI, net.Species("Li", charge=1)])


def test_phase_assumes_nothing_about_charge():
    # Electroneutrality is a law of the phase, not part of its declaration.
    net.Phase("space charge", [LI_ION])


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
    laws = {GRAPHITE: "a", GRAPHITE[LI]: "b", INTERCALATION: "c"}
    same = net.Phase("active material", [LATTICE, LI, E])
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
    ("reaction", "stoichiometry", "inner", "outer"),
    [
        (
            INTERCALATION,
            {GRAPHITE[LI]: -1, ELECTROLYTE[LI_ION]: 1, GRAPHITE[E]: 1},
            GRAPHITE,
            ELECTROLYTE,
        ),
        (
            SEI_INTERCALATION,
            {GRAPHITE[LI]: -1, SEI[LI_ION]: 1, GRAPHITE[E]: 1},
            GRAPHITE,
            SEI,
        ),
        (ELECTRON_TRANSFER, {SEI[E]: -1, GRAPHITE[E]: 1}, GRAPHITE, SEI),
        (ION_TRANSFER, {SEI[LI_ION]: -1, ELECTROLYTE[LI_ION]: 1}, SEI, ELECTROLYTE),
        (
            FORMATION,
            {
                SEI[PRODUCT]: -1,
                ELECTROLYTE[LI_ION]: 1,
                ELECTROLYTE[SOLVENT]: 1,
                SEI[E]: 1,
            },
            SEI,
            ELECTROLYTE,
        ),
    ],
)
def test_reactions_of_the_paper(reaction, stoichiometry, inner, outer):
    """Each reaction of SEI 2, in the direction in which a positive (anodic)
    current density runs it: the phase on the side of the active material
    loses the charge that the one on the side of the electrolyte gains."""
    assert dict(reaction.stoichiometry) == stoichiometry
    assert reaction.charge_into(outer) == 1
    assert reaction.charge_into(inner) == -1


def test_reaction_phases():
    assert INTERCALATION.phases == (GRAPHITE, ELECTROLYTE)
    assert FORMATION.phases == (SEI, ELECTROLYTE)
    within = net.Reaction(
        "pairing", ELECTROLYTE[LI_ION] + ELECTROLYTE[ANION] >> ELECTROLYTE[SOLVENT]
    )
    assert within.phases == (ELECTROLYTE,)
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


# Geometry ------------------------------------------------------------------------


COATED = net.PorousLayer(
    "negative electrode",
    [GRAPHITE, SEI, ELECTROLYTE],
    interfaces=[(GRAPHITE, SEI), (SEI, ELECTROLYTE)],
)
SEPARATOR = net.PorousLayer("separator", [ELECTROLYTE])


def test_porous_layer_is_a_mixture_of_phases():
    """Nothing says which phase is the solid or which fills the pores: the
    layer is the same whatever the order of its phases."""
    layer = net.PorousLayer("electrode", [GRAPHITE, ELECTROLYTE])
    assert layer.phases == (GRAPHITE, ELECTROLYTE)
    # two phases meet
    assert layer.interfaces == ((GRAPHITE, ELECTROLYTE),)
    assert str(layer) == "electrode: porous, of active material, electrolyte"
    # one phase has no interface, and the rest of the layer is inert
    assert SEPARATOR.interfaces == ()
    # two phases may be said not to meet
    apart = net.PorousLayer("electrode", [GRAPHITE, ELECTROLYTE], interfaces=[])
    assert apart.interfaces == ()


def test_porous_layer_of_many_phases_states_its_interfaces():
    assert COATED.interfaces == ((GRAPHITE, SEI), (SEI, ELECTROLYTE))
    with pytest.raises(ValueError, match="more than two phases") as error:
        net.PorousLayer("negative electrode", [GRAPHITE, SEI, ELECTROLYTE])
    assert "active material, SEI, electrolyte" in str(error.value)
    # any number of phases
    carbon = net.Phase("carbon", [E])
    four = net.PorousLayer(
        "electrode",
        [GRAPHITE, SEI, ELECTROLYTE, carbon],
        interfaces=[*COATED.interfaces, (carbon, GRAPHITE), (carbon, ELECTROLYTE)],
    )
    assert len(four.interfaces) == 4


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (lambda: net.PorousLayer(1, [GRAPHITE]), TypeError, "name of a layer"),
        (lambda: net.PorousLayer("l", GRAPHITE), TypeError, "phases as a list"),
        (lambda: net.PorousLayer("l", ["graphite"]), TypeError, "made of Phases"),
        (lambda: net.PorousLayer("l", []), ValueError, "has no phase"),
        (
            lambda: net.PorousLayer("l", [GRAPHITE, GRAPHITE]),
            ValueError,
            "has a phase twice",
        ),
        (
            lambda: net.PorousLayer("l", [GRAPHITE, SEI], interfaces=[GRAPHITE]),
            TypeError,
            "a pair of its phases",
        ),
        (
            lambda: net.PorousLayer(
                "l", [GRAPHITE, SEI], interfaces=[(GRAPHITE, ELECTROLYTE)]
            ),
            ValueError,
            "'electrolyte', which",
        ),
        (
            lambda: net.PorousLayer(
                "l", [GRAPHITE, SEI], interfaces=[(GRAPHITE, SEI), (SEI, GRAPHITE)]
            ),
            ValueError,
            "twice, or with itself",
        ),
        (
            lambda: net.PorousLayer(
                "l", [GRAPHITE, SEI], interfaces=[(GRAPHITE, GRAPHITE)]
            ),
            ValueError,
            "twice, or with itself",
        ),
        (lambda: net.BulkLayer(1, GRAPHITE), TypeError, "name of a layer"),
        (lambda: net.BulkLayer("foil", [GRAPHITE]), TypeError, "filled by a Phase"),
    ],
)
def test_layers_are_checked(make, error, message):
    with pytest.raises(error, match=message):
        make()


def test_stack_says_which_phases_meet():
    stack = net.Stack(COATED, SEPARATOR)
    assert stack.layers == (COATED, SEPARATOR)
    assert stack.phases == (GRAPHITE, SEI, ELECTROLYTE)
    assert [str(face) for face in stack.interfaces] == [
        "active material | SEI, in the negative electrode",
        "SEI | electrolyte, in the negative electrode",
    ]
    assert stack.meet(SEI, GRAPHITE) == stack.interfaces[:1]
    assert stack.meet(GRAPHITE, ELECTROLYTE) == ()
    # a face of a phase is known by what is on its other side
    assert stack.neighbours(SEI) == (GRAPHITE, ELECTROLYTE)
    assert stack.neighbours(GRAPHITE) == (SEI,)
    assert stack.layers_of(ELECTROLYTE) == (COATED, SEPARATOR)
    assert stack.layers_of(SEI) == (COATED,)
    assert str(stack) == (
        "negative electrode: porous, of active material, SEI, electrolyte\n"
        "separator: porous, of electrolyte"
    )
    assert stack == net.Stack(COATED, SEPARATOR)
    assert stack != net.Stack(SEPARATOR, COATED)
    assert hash(stack) == hash(net.Stack(COATED, SEPARATOR))


def test_interface_is_between_two_phases_in_any_order():
    stack = net.Stack(COATED, SEPARATOR)
    face = stack.interfaces[0]
    assert face.phases == {GRAPHITE, SEI}
    turned = net.PorousLayer(
        "negative electrode",
        [ELECTROLYTE, SEI, GRAPHITE],
        interfaces=[(SEI, GRAPHITE), (ELECTROLYTE, SEI)],
    )
    assert net.Stack(turned).interfaces[0] == face
    assert hash(net.Stack(turned).interfaces[0]) == hash(face)
    # the same pair of phases in another layer is another interface
    elsewhere = net.PorousLayer("positive electrode", [GRAPHITE, SEI])
    assert net.Stack(elsewhere).interfaces[0] != face


def test_bulk_layer_meets_every_phase_of_the_layer_next_to_it():
    """Its face is a plane, which cuts through every phase of the layer
    beside it. Two porous layers meet only through the phases they share."""
    lithium = net.Phase("lithium", [LI, E])
    foil = net.BulkLayer("foil", lithium)
    assert foil.phases == (lithium,)
    assert str(foil) == "foil: bulk, of lithium"
    stack = net.Stack(foil, COATED, SEPARATOR)
    plane = "between the foil and the negative electrode"
    assert [str(face) for face in stack.interfaces][2:] == [
        f"lithium | active material, {plane}",
        f"lithium | SEI, {plane}",
        f"lithium | electrolyte, {plane}",
    ]
    assert stack.neighbours(lithium) == (GRAPHITE, SEI, ELECTROLYTE)
    # and not the phases of layers further away
    assert net.Stack(foil, SEPARATOR, COATED).neighbours(lithium) == (ELECTROLYTE,)
    # a phase does not meet itself across a plane
    assert net.Stack(foil, net.BulkLayer("more foil", lithium)).interfaces == ()


def test_stack_is_checked():
    with pytest.raises(TypeError, match="made of layers"):
        net.Stack([COATED, SEPARATOR])
    with pytest.raises(ValueError, match="at least one layer"):
        net.Stack()
    with pytest.raises(ValueError, match="need different names"):
        net.Stack(SEPARATOR, SEPARATOR)
    other = net.Phase("electrolyte", [LI_ION])
    with pytest.raises(ValueError, match="more than one phase called 'electrolyte'"):
        net.Stack(COATED, net.PorousLayer("separator", [other]))
