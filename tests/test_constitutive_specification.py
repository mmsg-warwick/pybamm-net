"""The constitutive specification of a model: slots, defaults, unknowns."""

import subprocess
import sys

import pytest

import pybamm_net as net
from pybamm_net.definition import Law, PhaseLaws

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

GRAPHITE = net.Phase("graphite", PARTICLES, [LATTICE, LI, E])
ELECTROLYTE = net.Phase("electrolyte", PORES, [SOLVENT, LI_ION, ANION])
SEI = net.Phase("SEI", LAYER, [PRODUCT, LI_ION, E])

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

GRAPHITE_LAWS = [
    net.LatticeGas(LI, LATTICE),
    net.LatticeDiffusion(LI),
    net.Conduction(E),
]
ELECTROLYTE_LAWS = [
    net.SolvationMixture(SOLVENT, LI_ION, ANION),
    net.TwoCarrierTransport(LI_ION, ANION),
]
SEI_LAWS = [net.LatticeGas(LI_ION, PRODUCT), net.TwoCarrierTransport(LI_ION, E)]
ASSUMED = [net.Incompressible(), net.Electroneutral()]


def constitutive(**changes):
    laws = {GRAPHITE: GRAPHITE_LAWS, ELECTROLYTE: ELECTROLYTE_LAWS, SEI: SEI_LAWS}
    return net.Constitutive(
        laws | changes.pop("laws", {}),
        defaults=changes.pop("defaults", [*ASSUMED, net.ButlerVolmer()]),
    )


# Laws ---------------------------------------------------------------------------


def test_laws_name_their_species():
    assert net.LatticeGas(LI, LATTICE).species == (LI, LATTICE)
    assert net.LatticeGas(LI, LATTICE).compositions == (LI,)
    assert net.SolvationMixture(SOLVENT, LI_ION, ANION).compositions == (LI_ION,)
    assert net.RedlichKister(LI, LATTICE, terms=3).compositions == (LI,)
    assert net.TwoCarrierTransport(LI_ION, ANION).moves == (LI_ION, ANION)
    assert net.Incompressible().species == ()


def test_laws_fill_slots():
    slots = {
        net.LatticeGas(LI, LATTICE): "mixing",
        net.Incompressible(): "mechanics",
        net.Electroneutral(): "charge",
        net.Conduction(E): "transport",
        net.ButlerVolmer(): "kinetics",
        net.Equilibrium(): "kinetics",
        net.OneWay(net.ButlerVolmer(), "backward"): "kinetics",
    }
    for law, slot in slots.items():
        assert isinstance(law, Law)
        assert law.slot == slot


def test_laws_print_as_written():
    assert str(net.LatticeGas(LI, LATTICE)) == "LatticeGas(guest=Li, host=lattice)"
    assert (
        str(net.RedlichKister(LI, LATTICE)) == "RedlichKister(guest=Li, host=lattice)"
    )
    assert str(net.RedlichKister(LI, LATTICE, terms=3)).endswith("terms=3)")
    assert str(net.Incompressible()) == "Incompressible"
    assert str(net.TwoCarrierTransport(LI_ION, E)) == "TwoCarrierTransport(Li+, e-)"
    assert str(net.OneWay(net.ButlerVolmer(), "backward")) == (
        "OneWay(ButlerVolmer, 'backward')"
    )


def test_laws_check_their_species():
    with pytest.raises(TypeError, match="needs Species"):
        net.LatticeDiffusion("Li")
    with pytest.raises(ValueError, match="given a species twice"):
        net.LatticeGas(LI, LI)
    with pytest.raises(ValueError, match="needs a charged species"):
        net.Conduction(LI)
    with pytest.raises(ValueError, match="needs charged species"):
        net.TwoCarrierTransport(LI_ION, SOLVENT)
    with pytest.raises(ValueError, match="opposite charges"):
        net.SolvationMixture(SOLVENT, ANION, LI_ION)
    with pytest.raises(ValueError, match="neutral solvent"):
        net.SolvationMixture(E, LI_ION, ANION)
    with pytest.raises(ValueError, match="at least one term"):
        net.RedlichKister(LI, LATTICE, terms=0)
    with pytest.raises(TypeError, match="number of terms"):
        net.RedlichKister(LI, LATTICE, terms=2.0)


def test_one_way_refers_to_the_equation():
    with pytest.raises(ValueError, match='"forward" or "backward"'):
        net.OneWay(net.ButlerVolmer(), "cathodic")
    for law in (net.Equilibrium(), net.OneWay(net.ButlerVolmer(), "forward"), "BV"):
        with pytest.raises(TypeError, match="needs a law for the rate"):
            net.OneWay(law, "forward")


# The specification --------------------------------------------------------------


def test_laws_are_given_per_phase_and_reaction():
    with pytest.raises(TypeError, match="for a Phase or a Reaction"):
        net.Constitutive({"graphite": GRAPHITE_LAWS})
    with pytest.raises(TypeError, match="must be laws"):
        net.Constitutive({GRAPHITE: ["lattice gas"]})
    with pytest.raises(TypeError, match="default must be a law"):
        net.Constitutive({}, defaults=["incompressible"])


def test_a_law_goes_in_a_slot_of_its_owner():
    with pytest.raises(ValueError, match="law of kinetics, which phase 'graphite'"):
        net.Constitutive({GRAPHITE: [net.ButlerVolmer()]})
    with pytest.raises(ValueError, match="law of charge, which reaction"):
        net.Constitutive({INTERCALATION: net.Electroneutral()})
    with pytest.raises(ValueError, match="two laws of kinetics"):
        net.Constitutive({INTERCALATION: [net.ButlerVolmer(), net.Equilibrium()]})


def test_a_slot_is_filled_once():
    with pytest.raises(ValueError, match="phase 'graphite' is given two laws of mix"):
        net.Constitutive({GRAPHITE: [*GRAPHITE_LAWS, net.RedlichKister(LI, LATTICE)]})
    with pytest.raises(ValueError, match="the defaults is given two laws of charge"):
        net.Constitutive({}, defaults=[net.Electroneutral(), net.Electroneutral()])


def test_transport_has_a_law_per_species():
    net.Constitutive({GRAPHITE: GRAPHITE_LAWS})
    with pytest.raises(ValueError, match="two transport laws for 'e-'"):
        net.Constitutive({SEI: [net.TwoCarrierTransport(LI_ION, E), net.Conduction(E)]})


def test_laws_name_species_of_their_phase():
    with pytest.raises(ValueError, match="names 'anion', which is not a species of"):
        net.Constitutive({SEI: [net.TwoCarrierTransport(LI_ION, ANION)]})


def test_a_default_names_no_species():
    with pytest.raises(ValueError, match=r"cannot be a default.*names species"):
        net.Constitutive({}, defaults=[net.LatticeDiffusion(LI)])


def test_defaults_fill_empty_slots_only():
    laws = constitutive().of_phase(GRAPHITE)
    assert isinstance(laws, PhaseLaws)
    assert laws.laws == (
        net.LatticeGas(LI, LATTICE),
        net.Incompressible(),
        net.Electroneutral(),
        net.LatticeDiffusion(LI),
        net.Conduction(E),
    )
    assert laws.from_defaults == (net.Incompressible(), net.Electroneutral())
    assert laws.mixing == net.LatticeGas(LI, LATTICE)
    assert laws.slot("transport") == (net.LatticeDiffusion(LI), net.Conduction(E))

    stated = constitutive(laws={GRAPHITE: [*GRAPHITE_LAWS, net.Incompressible()]})
    assert stated.of_phase(GRAPHITE).laws == laws.laws
    assert stated.of_phase(GRAPHITE).from_defaults == (net.Electroneutral(),)


def test_a_default_is_the_same_as_stating_it():
    explicit = net.Constitutive({GRAPHITE: [*GRAPHITE_LAWS, *ASSUMED]})
    assert explicit.of_phase(GRAPHITE).laws == constitutive().of_phase(GRAPHITE).laws
    assert explicit.of_phase(GRAPHITE).from_defaults == ()


def test_kinetics_and_their_default():
    one_way = net.OneWay(net.ButlerVolmer(), "backward")
    laws = constitutive(laws={FORMATION: one_way})
    assert laws.of_reaction(FORMATION) == one_way
    assert not laws.is_default(FORMATION)
    assert laws.of_reaction(ION_TRANSFER) == net.ButlerVolmer()
    assert laws.is_default(ION_TRANSFER)


def test_an_empty_slot_is_an_error():
    laws = constitutive(defaults=[net.Incompressible()])
    with pytest.raises(ValueError, match="Phase 'graphite' has no law of charge"):
        laws.of_phase(GRAPHITE)
    with pytest.raises(ValueError, match="Reaction 'formation' has no law of kinet"):
        laws.of_reaction(FORMATION)
    with pytest.raises(ValueError, match="no law of mixing, transport"):
        net.Constitutive({}, defaults=ASSUMED).of_phase(GRAPHITE)


def test_a_law_needs_the_laws_it_was_written_for():
    laws = net.Constitutive({ELECTROLYTE: ELECTROLYTE_LAWS})
    with pytest.raises(ValueError, match="no law of mechanics, charge"):
        laws.of_phase(ELECTROLYTE)

    class Compressible(Law):
        slot = "mechanics"

    laws = net.Constitutive(
        {ELECTROLYTE: [*ELECTROLYTE_LAWS, Compressible(), net.Electroneutral()]}
    )
    with pytest.raises(ValueError, match="holds for a phase that is Incompressible"):
        laws.of_phase(ELECTROLYTE)


# Unknowns -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("phase", "species"), [(GRAPHITE, LI), (ELECTROLYTE, LI_ION), (SEI, LI_ION)]
)
def test_unknowns_of_the_phases_of_the_paper(phase, species):
    """Three species and two constraints leave one occupancy, and the potential
    that electroneutrality brings in: the unknowns of the models as they are."""
    unknowns = constitutive().of_phase(phase).unknowns
    assert unknowns.compositions == (species,)
    assert unknowns.multipliers == ("potential",)
    assert unknowns.not_solved == ("pressure",)
    assert str(unknowns) == f"occupancy of {species.name}, potential"


def test_species_and_constraints_must_leave_what_mixing_describes():
    salt = net.Species("salt")
    four = net.Phase("electrolyte", PORES, [SOLVENT, LI_ION, ANION, salt])
    laws = net.Constitutive({four: ELECTROLYTE_LAWS}, defaults=ASSUMED)
    with pytest.raises(
        ValueError, match=r"4 species and 2 constraints, which leave 2.*function of 1"
    ):
        laws.of_phase(four)


# The model ----------------------------------------------------------------------


def model(**changes):
    reactions = [SEI_INTERCALATION, ELECTRON_TRANSFER, ION_TRANSFER, FORMATION]
    laws = {
        ELECTRON_TRANSFER: net.Equilibrium(),
        FORMATION: net.OneWay(net.ButlerVolmer(), "backward"),
    }
    return net.Model(
        changes.pop("phases", [GRAPHITE, ELECTROLYTE, SEI]),
        changes.pop("reactions", reactions),
        constitutive(laws=laws | changes.pop("laws", {}), **changes),
    )


def test_model_resolves_its_laws():
    sei_cell = model()
    assert sei_cell.laws(SEI).mixing == net.LatticeGas(LI_ION, PRODUCT)
    assert sei_cell.kinetics(ELECTRON_TRANSFER) == net.Equilibrium()
    assert sei_cell.kinetics(ION_TRANSFER) == net.ButlerVolmer()
    assert {phase.name: str(u) for phase, u in sei_cell.unknowns.items()} == {
        "graphite": "occupancy of Li, potential",
        "electrolyte": "occupancy of Li+, potential",
        "SEI": "occupancy of Li+, potential",
    }


def test_model_prints_what_was_resolved():
    printed = str(model())
    assert (
        "SEI (SEI product, Li+, e-)\n"
        "  mixing: LatticeGas(guest=Li+, host=SEI product)\n"
        "  mechanics: Incompressible (default)\n"
        "  charge: Electroneutral (default)\n"
        "  transport: TwoCarrierTransport(Li+, e-)\n"
        "  unknowns: occupancy of Li+, potential\n"
        "  not solved for: pressure\n"
    ) in printed
    assert (
        "formation: SEI product|SEI >> Li+|electrolyte + solvent|electrolyte + e-|SEI\n"
        "  kinetics: OneWay(ButlerVolmer, 'backward')"
    ) in printed
    assert (
        "ion transfer: Li+|SEI >> Li+|electrolyte\n  kinetics: ButlerVolmer (default)"
    ) in printed


def test_model_is_checked_to_be_complete():
    with pytest.raises(ValueError, match="Phase 'SEI' has no law of mixing"):
        model(laws={SEI: [net.TwoCarrierTransport(LI_ION, E)]})
    with pytest.raises(
        ValueError, match="Reaction 'SEI intercalation' has no law of kin"
    ):
        model(defaults=ASSUMED)


def test_model_is_checked_to_be_consistent():
    with pytest.raises(ValueError, match="phase 'SEI', which is not a phase of the"):
        model(phases=[GRAPHITE, ELECTROLYTE])
    with pytest.raises(ValueError, match="Laws are given for reaction 'intercalat"):
        model(laws={INTERCALATION: net.ButlerVolmer()})
    with pytest.raises(ValueError, match="more than one phase called 'SEI'"):
        model(phases=[GRAPHITE, ELECTROLYTE, SEI, net.Phase("SEI", PORES, [LI])])
    with pytest.raises(ValueError, match="more than one reaction called 'formation'"):
        model(reactions=[FORMATION, FORMATION])
    other = net.Phase("binder", PORES, [LI])
    with pytest.raises(ValueError, match="more than one phase in region 'pores'"):
        model(phases=[GRAPHITE, ELECTROLYTE, SEI, other])


def test_specification_does_not_import_pybamm():
    code = "import sys, pybamm_net; sys.exit('pybamm' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
