"""The constitutive specification of a model: slots, defaults, unknowns."""

import pytest

import pybamm_net as net
from pybamm_net.definition import Law, Mechanics, ResolvedPhase

LATTICE = net.Species("lattice", charge=1)
LI = net.Species("Li")
E = net.Species("e-", charge=-1)
SOLVENT = net.Species("solvent")
LI_ION = net.Species("Li+", charge=1)
ANION = net.Species("anion", charge=-1)
PRODUCT = net.Species("SEI product")

GRAPHITE = net.Phase("graphite", [LATTICE, LI, E])
ELECTROLYTE = net.Phase("electrolyte", [SOLVENT, LI_ION, ANION])
SEI = net.Phase("SEI", [PRODUCT, LI_ION, E])
BARE = net.Stack(net.PorousLayer("electrode", [GRAPHITE, ELECTROLYTE]))
COVERED = net.Stack(
    net.PorousLayer(
        "electrode",
        [GRAPHITE, SEI, ELECTROLYTE],
        interfaces=[(GRAPHITE, SEI), (SEI, ELECTROLYTE)],
    )
)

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
    ELECTROLYTE[LI_ION] + ELECTROLYTE[SOLVENT] + SEI[E] >> SEI[PRODUCT],
)

GRAPHITE_TRANSPORT = [
    net.LatticeDiffusion(LI),
    net.Conduction(E),
    net.Immobile(LATTICE),
]
GRAPHITE_LAWS = net.PhaseLaws(
    mixing=net.LatticeGas(LI, LATTICE), transport=GRAPHITE_TRANSPORT
)
ELECTROLYTE_LAWS = net.PhaseLaws(
    mixing=net.SolvationMixture(SOLVENT, LI_ION, ANION),
    transport=net.TwoCarrierTransport(LI_ION, ANION, medium=SOLVENT),
)
SEI_LAWS = net.PhaseLaws(
    mixing=net.LatticeGas(LI_ION, PRODUCT),
    transport=[net.TwoCarrierTransport(LI_ION, E), net.Immobile(PRODUCT)],
)
ASSUMED = {"mechanics": net.Incompressible(), "charge": net.Electroneutral()}
DEFAULTS = net.Defaults(
    **ASSUMED, kinetics=net.ButlerVolmer(), volume=net.VolumeConserving()
)
ONE_WAY = net.ForwardOnly(net.ButlerVolmer())


def constitutive(laws=None, defaults=DEFAULTS):
    stated = {GRAPHITE: GRAPHITE_LAWS, ELECTROLYTE: ELECTROLYTE_LAWS, SEI: SEI_LAWS}
    return net.Constitutive(stated | (laws or {}), defaults=defaults)


# Laws ---------------------------------------------------------------------------


def test_laws_name_their_species():
    assert net.LatticeGas(LI, LATTICE).species == (LI, LATTICE)
    assert net.LatticeGas(LI, LATTICE).compositions == (LI,)
    assert net.LatticeGas(LI, LATTICE).filler == LATTICE
    solvation = net.SolvationMixture(SOLVENT, LI_ION, ANION)
    assert (solvation.compositions, solvation.filler) == ((LI_ION,), SOLVENT)
    assert net.RedlichKister(LI, LATTICE, terms=3).compositions == (LI,)
    assert net.RedlichKister(LI, LATTICE).filler == LATTICE
    assert net.TwoCarrierTransport(LI_ION, E).species == (LI_ION, E)
    assert net.TwoCarrierTransport(LI_ION, ANION, medium=SOLVENT).species == (
        LI_ION,
        ANION,
        SOLVENT,
    )
    assert net.Immobile(LATTICE).species == (LATTICE,)
    assert net.Incompressible().species == ()


def test_measured_mixing_is_a_law_of_mixing():
    law = net.MeasuredMixing(LI, LATTICE)
    assert law.slot == "mixing"
    assert law.compositions == (LI,)
    assert law.filler == LATTICE
    laws = net.Constitutive(
        {GRAPHITE: net.PhaseLaws(mixing=law, transport=GRAPHITE_TRANSPORT)},
        defaults=DEFAULTS,
    )
    resolved = laws.of_phase(GRAPHITE)
    assert resolved.unknowns.compositions == (LI,)
    assert "mixing: MeasuredMixing(guest=Li, host=lattice)" in str(resolved)


def test_laws_fill_slots():
    slots = {
        net.LatticeGas(LI, LATTICE): "mixing",
        net.Incompressible(): "mechanics",
        net.Electroneutral(): "charge",
        net.Conduction(E): "transport",
        net.Immobile(LATTICE): "transport",
        net.ButlerVolmer(): "kinetics",
        net.Equilibrium(): "kinetics",
        ONE_WAY: "kinetics",
        net.VolumeConserving(): "volume",
    }
    for law, slot in slots.items():
        assert isinstance(law, Law)
        assert law.slot == slot


def test_constraints_bring_in_a_multiplier():
    assert net.Electroneutral().multiplier == "potential"
    assert net.Electroneutral().multiplier_solved
    assert net.Incompressible().multiplier == "pressure"
    assert not net.Incompressible().multiplier_solved


def test_laws_print_as_written():
    assert str(net.LatticeGas(LI, LATTICE)) == "LatticeGas(guest=Li, host=lattice)"
    assert (
        str(net.RedlichKister(LI, LATTICE)) == "RedlichKister(guest=Li, host=lattice)"
    )
    assert str(net.RedlichKister(LI, LATTICE, terms=3)).endswith("terms=3)")
    assert str(net.Incompressible()) == "Incompressible"
    assert str(net.Immobile(LATTICE)) == "Immobile(lattice)"
    assert str(net.TwoCarrierTransport(LI_ION, E)) == "TwoCarrierTransport(Li+, e-)"
    assert str(net.TwoCarrierTransport(LI_ION, ANION, medium=SOLVENT)) == (
        "TwoCarrierTransport(Li+, anion, medium=solvent)"
    )
    assert str(ONE_WAY) == "ForwardOnly(ButlerVolmer)"


def test_laws_check_their_species():
    with pytest.raises(TypeError, match="needs Species"):
        net.LatticeDiffusion("Li")
    with pytest.raises(TypeError, match="needs Species"):
        net.TwoCarrierTransport(LI_ION, ANION, medium="solvent")
    with pytest.raises(ValueError, match="given a species twice"):
        net.LatticeGas(LI, LI)
    with pytest.raises(ValueError, match="given a species twice"):
        net.TwoCarrierTransport(LI_ION, ANION, medium=ANION)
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


def test_forward_only_takes_a_law_for_the_rate():
    """Its direction is that of the equation, so there is none to give."""
    with pytest.raises(TypeError):
        net.ForwardOnly(net.ButlerVolmer(), "backward")
    for law in (net.Equilibrium(), ONE_WAY, "BV"):
        with pytest.raises(TypeError, match="needs a law for the rate"):
            net.ForwardOnly(law)


# Laws by slot -------------------------------------------------------------------


def test_each_slot_takes_its_own_kind_of_law():
    with pytest.raises(TypeError, match="mixing= takes a law of mixing"):
        net.PhaseLaws(mixing=net.Incompressible())
    with pytest.raises(TypeError, match="mechanics= takes a law of mechanics"):
        net.PhaseLaws(mechanics=net.Electroneutral())
    with pytest.raises(TypeError, match="charge= takes a law of charge"):
        net.PhaseLaws(charge="neutral")
    with pytest.raises(TypeError, match="transport= takes a law of transport"):
        net.PhaseLaws(transport=[net.LatticeGas(LI, LATTICE)])
    with pytest.raises(TypeError, match="kinetics= takes a law of kinetics"):
        net.ReactionLaws(kinetics=net.VolumeConserving())
    with pytest.raises(TypeError, match="volume= takes a law of volume"):
        net.ReactionLaws(volume=net.ButlerVolmer())
    with pytest.raises(TypeError, match="Defaults: charge= takes a law of charge"):
        net.Defaults(charge=net.Incompressible())


def test_only_laws_without_species_can_be_defaults():
    with pytest.raises(TypeError, match="unexpected keyword argument 'mixing'"):
        net.Defaults(mixing=net.LatticeGas(LI, LATTICE))
    with pytest.raises(TypeError, match="unexpected keyword argument 'transport'"):
        net.Defaults(transport=net.Immobile(LATTICE))


def test_transport_is_one_law_or_several():
    one = net.PhaseLaws(transport=net.Immobile(LATTICE))
    assert one.transport == (net.Immobile(LATTICE),)
    assert net.PhaseLaws(transport=GRAPHITE_TRANSPORT).transport == tuple(
        GRAPHITE_TRANSPORT
    )
    assert GRAPHITE_LAWS.laws == (net.LatticeGas(LI, LATTICE), *GRAPHITE_TRANSPORT)


def test_a_species_is_accounted_for_once():
    with pytest.raises(ValueError, match="Two transport laws account for 'e-'"):
        net.PhaseLaws(transport=[net.TwoCarrierTransport(LI_ION, E), net.Conduction(E)])
    with pytest.raises(ValueError, match="Two transport laws account for 'solvent'"):
        net.PhaseLaws(
            transport=[
                net.TwoCarrierTransport(LI_ION, ANION, medium=SOLVENT),
                net.Immobile(SOLVENT),
            ]
        )


# The specification --------------------------------------------------------------


def test_laws_are_given_per_phase_and_reaction():
    with pytest.raises(TypeError, match="for a Phase or a Reaction"):
        net.Constitutive({"graphite": GRAPHITE_LAWS})
    with pytest.raises(TypeError, match="phase 'graphite' are given as PhaseLaws"):
        net.Constitutive({GRAPHITE: [net.LatticeGas(LI, LATTICE)]})
    with pytest.raises(TypeError, match="phase 'graphite' are given as PhaseLaws"):
        net.Constitutive({GRAPHITE: net.ReactionLaws()})
    with pytest.raises(TypeError, match="reaction 'formation' are given as Reaction"):
        net.Constitutive({FORMATION: ONE_WAY})
    with pytest.raises(TypeError, match="defaults= takes Defaults"):
        net.Constitutive({}, defaults=[net.Incompressible()])


def test_laws_name_species_of_their_phase():
    laws = net.PhaseLaws(transport=net.TwoCarrierTransport(LI_ION, ANION))
    with pytest.raises(ValueError, match="names 'anion', which is not a species of"):
        net.Constitutive({SEI: laws})
    with pytest.raises(ValueError, match="names 'lattice', which is not a species"):
        net.Constitutive({SEI: net.PhaseLaws(mixing=net.LatticeGas(LI_ION, LATTICE))})


def test_defaults_fill_empty_slots_only():
    resolved = constitutive().of_phase(GRAPHITE)
    assert isinstance(resolved, ResolvedPhase)
    assert resolved.laws == net.PhaseLaws(
        mixing=net.LatticeGas(LI, LATTICE), transport=GRAPHITE_TRANSPORT, **ASSUMED
    )
    assert resolved.from_defaults == ("mechanics", "charge")

    stated = net.PhaseLaws(
        mixing=net.LatticeGas(LI, LATTICE),
        mechanics=net.Incompressible(),
        transport=GRAPHITE_TRANSPORT,
    )
    again = constitutive({GRAPHITE: stated}).of_phase(GRAPHITE)
    assert again.laws == resolved.laws
    assert again.from_defaults == ("charge",)


def test_a_default_is_the_same_as_stating_it():
    stated = net.PhaseLaws(
        mixing=net.LatticeGas(LI, LATTICE), transport=GRAPHITE_TRANSPORT, **ASSUMED
    )
    explicit = net.Constitutive({GRAPHITE: stated}).of_phase(GRAPHITE)
    assert explicit.laws == constitutive().of_phase(GRAPHITE).laws
    assert explicit.from_defaults == ()
    assert explicit.unknowns == constitutive().of_phase(GRAPHITE).unknowns


def test_a_stated_law_is_not_replaced():
    class Rigid(Mechanics):
        multiplier = "stress"
        fixes = "holds its place"

    stated = net.PhaseLaws(
        mixing=net.LatticeGas(LI_ION, PRODUCT),
        mechanics=Rigid(),
        transport=SEI_LAWS.transport,
    )
    # LatticeGas is written for an incompressible phase, and says so
    with pytest.raises(ValueError, match="holds for a phase that is Incompressible"):
        constitutive({SEI: stated}).of_phase(SEI)


def test_laws_of_a_reaction_and_their_defaults():
    laws = constitutive({FORMATION: net.ReactionLaws(kinetics=ONE_WAY)})
    formation = laws.of_reaction(FORMATION)
    assert formation.laws == net.ReactionLaws(ONE_WAY, net.VolumeConserving())
    assert formation.from_defaults == ("volume",)
    ion_transfer = laws.of_reaction(ION_TRANSFER)
    assert ion_transfer.laws.kinetics == net.ButlerVolmer()
    assert ion_transfer.from_defaults == ("kinetics", "volume")


# What is missing ----------------------------------------------------------------


def test_an_empty_slot_is_missing():
    laws = constitutive(defaults=net.Defaults(mechanics=net.Incompressible()))
    assert laws.gaps(GRAPHITE) == ["no law of charge"]
    assert laws.gaps(FORMATION) == ["no law of kinetics", "no law of volume"]
    assert constitutive().gaps(GRAPHITE) == []
    with pytest.raises(net.IncompleteModelError, match="graphite: no law of charge"):
        laws.of_phase(GRAPHITE)
    with pytest.raises(net.IncompleteModelError, match="formation: no law of kin"):
        laws.of_reaction(FORMATION)


def test_a_species_without_a_transport_law_is_missing():
    partial = net.PhaseLaws(
        mixing=net.LatticeGas(LI, LATTICE), transport=net.LatticeDiffusion(LI)
    )
    assert constitutive({GRAPHITE: partial}).gaps(GRAPHITE) == [
        "lattice has no transport law",
        "e- has no transport law",
    ]
    no_medium = net.PhaseLaws(
        mixing=net.SolvationMixture(SOLVENT, LI_ION, ANION),
        transport=net.TwoCarrierTransport(LI_ION, ANION),
    )
    assert constitutive({ELECTROLYTE: no_medium}).gaps(ELECTROLYTE) == [
        "solvent has no transport law"
    ]


def test_a_phase_without_laws_lacks_those_that_name_species():
    assert net.Constitutive({}, defaults=DEFAULTS).gaps(GRAPHITE) == [
        "no law of mixing",
        "no law of transport",
    ]
    assert net.Constitutive({}, defaults=DEFAULTS).gaps(FORMATION) == []


def test_everything_missing_is_reported_at_once():
    partial = net.PhaseLaws(
        mixing=net.LatticeGas(LI, LATTICE), transport=net.LatticeDiffusion(LI)
    )
    laws = net.Constitutive(
        {GRAPHITE: partial}, defaults=net.Defaults(mechanics=net.Incompressible())
    )
    with pytest.raises(net.IncompleteModelError) as error:
        net.Definition(BARE, [INTERCALATION], laws)
    assert str(error.value).splitlines() == [
        "Laws are missing. State them, or give a default where one can be given.",
        "  graphite:      no law of charge; lattice has no transport law; "
        "e- has no transport law",
        "  electrolyte:   no law of mixing; no law of charge; no law of transport",
        "  intercalation: no law of kinetics; no law of volume",
    ]
    assert isinstance(error.value, ValueError)


# Unknowns -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("phase", "unknown", "filler", "balancing"),
    [
        (GRAPHITE, LI, LATTICE, E),
        (ELECTROLYTE, LI_ION, SOLVENT, ANION),
        (SEI, LI_ION, PRODUCT, E),
    ],
)
def test_unknowns_of_the_phases_of_the_paper(phase, unknown, filler, balancing):
    """Three species and two constraints leave one occupancy, and the potential
    that electroneutrality brings in: the unknowns of the models as they are."""
    unknowns = constitutive().of_phase(phase).unknowns
    assert unknowns.compositions == (unknown,)
    assert unknowns.multipliers == ("potential",)
    assert unknowns.not_solved == ("pressure",)
    assert unknowns.fixed == (
        (filler, net.Incompressible()),
        (balancing, net.Electroneutral()),
    )
    assert str(unknowns) == f"occupancy of {unknown.name}, potential"


def test_species_and_constraints_must_leave_what_mixing_describes():
    pairs = net.Species("ion pairs")
    four = net.Phase("electrolyte", [SOLVENT, LI_ION, ANION, pairs])
    stated = net.PhaseLaws(
        mixing=ELECTROLYTE_LAWS.mixing,
        transport=[*ELECTROLYTE_LAWS.transport, net.Immobile(pairs)],
    )
    with pytest.raises(
        ValueError, match=r"4 species and 2 constraints, which leave 2.*function of 1"
    ):
        net.Constitutive({four: stated}, defaults=DEFAULTS).of_phase(four)


def test_electroneutrality_needs_charges_that_cancel():
    # A lattice without a charge leaves the electrons nothing to balance.
    neutral = net.Species("lattice")
    phase = net.Phase("graphite", [neutral, LI, E])
    stated = net.PhaseLaws(
        mixing=net.LatticeGas(LI, neutral),
        transport=[net.LatticeDiffusion(LI), net.Conduction(E), net.Immobile(neutral)],
    )
    with pytest.raises(ValueError, match="composition of 'e-', but no species"):
        net.Constitutive({phase: stated}, defaults=DEFAULTS).of_phase(phase)
    # and what it fixes must have a charge
    swapped = net.PhaseLaws(
        mixing=net.LatticeGas(E, LATTICE),
        transport=[net.LatticeDiffusion(LI), net.Conduction(E), net.Immobile(LATTICE)],
    )
    with pytest.raises(ValueError, match="composition of 'Li', which has no charge"):
        net.Constitutive({GRAPHITE: swapped}, defaults=DEFAULTS).of_phase(GRAPHITE)


# The definition ----------------------------------------------------------------------

SEI_REACTIONS = [SEI_INTERCALATION, ELECTRON_TRANSFER, ION_TRANSFER, FORMATION]
SEI_REACTION_LAWS = {
    ELECTRON_TRANSFER: net.ReactionLaws(kinetics=net.Equilibrium()),
    FORMATION: net.ReactionLaws(kinetics=ONE_WAY),
}


def defined(reactions=SEI_REACTIONS, laws=None, geometry=COVERED):
    return net.Definition(
        geometry, reactions, constitutive(SEI_REACTION_LAWS | (laws or {}))
    )


def test_definition_resolves_its_laws():
    sei_cell = defined()
    assert sei_cell.laws(SEI).laws.mixing == net.LatticeGas(LI_ION, PRODUCT)
    assert sei_cell.laws(ELECTRON_TRANSFER).laws.kinetics == net.Equilibrium()
    assert sei_cell.laws(ION_TRANSFER).laws.kinetics == net.ButlerVolmer()
    assert sei_cell.laws(FORMATION).laws.volume == net.VolumeConserving()
    assert {phase.name: str(u) for phase, u in sei_cell.unknowns.items()} == {
        "graphite": "occupancy of Li, potential",
        "electrolyte": "occupancy of Li+, potential",
        "SEI": "occupancy of Li+, potential",
    }


def test_definition_prints_what_was_resolved():
    printed = str(defined())
    assert (
        "SEI (SEI product, Li+, e-)\n"
        "  mixing: LatticeGas(guest=Li+, host=SEI product)\n"
        "  mechanics: Incompressible (default)\n"
        "  charge: Electroneutral (default)\n"
        "  transport: TwoCarrierTransport(Li+, e-), Immobile(SEI product)\n"
        "  unknowns: occupancy of Li+, potential\n"
        "  fixed: SEI product fills the rest (Incompressible), "
        "e- balances the charge (Electroneutral)\n"
        "  not solved for: pressure\n"
    ) in printed
    assert (
        "electrolyte (solvent, Li+, anion)\n"
        "  mixing: SolvationMixture(solvent=solvent, cation=Li+, anion=anion)\n"
        "  mechanics: Incompressible (default)\n"
        "  charge: Electroneutral (default)\n"
        "  transport: TwoCarrierTransport(Li+, anion, medium=solvent)\n"
        "  unknowns: occupancy of Li+, potential\n"
        "  fixed: solvent fills the rest (Incompressible), "
        "anion balances the charge (Electroneutral)\n"
    ) in printed
    assert (
        "formation: Li+|electrolyte + solvent|electrolyte + e-|SEI >> SEI product|SEI\n"
        "  kinetics: ForwardOnly(ButlerVolmer)\n"
        "  volume: VolumeConserving (default)"
    ) in printed
    assert (
        "ion transfer: Li+|SEI >> Li+|electrolyte\n  kinetics: ButlerVolmer (default)\n"
    ) in printed


def test_definition_is_checked_to_be_consistent():
    with pytest.raises(ValueError, match="phase 'SEI', which is not a phase of the"):
        defined(geometry=BARE)
    with pytest.raises(ValueError, match="Laws are given for reaction 'intercalat"):
        defined(laws={INTERCALATION: net.ReactionLaws()})
    with pytest.raises(ValueError, match="more than one reaction called 'formation'"):
        defined(reactions=[FORMATION, FORMATION])
    with pytest.raises(TypeError, match="geometry of a model is a Stack"):
        defined(geometry=[(GRAPHITE, ELECTROLYTE)])
    with pytest.raises(TypeError, match=r"Reactions.*got the Phase 'graphite'"):
        defined(reactions=[GRAPHITE, ELECTROLYTE])
    with pytest.raises(TypeError, match=r"Reactions.*got 'formation'"):
        defined(reactions=["formation"])


def test_definition_takes_its_phases_from_its_geometry():
    """The phases of a model are those of its layers, and a reaction between
    two of them takes place on their interface."""
    sei_cell = defined()
    assert sei_cell.phases == (GRAPHITE, SEI, ELECTROLYTE)
    with pytest.raises(
        ValueError, match="'graphite' and 'electrolyte', which have no interface"
    ) as error:
        defined(reactions=[*SEI_REACTIONS, INTERCALATION])
    assert "with that pair among its interfaces" in str(error.value)
    inner, outer = COVERED.interfaces
    assert sei_cell.interfaces(FORMATION) == (outer,)
    assert sei_cell.interfaces(SEI_INTERCALATION) == (inner,)
    assert sei_cell.on(inner) == (SEI_INTERCALATION, ELECTRON_TRANSFER)
    assert sei_cell.on(outer) == (ION_TRANSFER, FORMATION)
    printed = str(sei_cell)
    assert "electrode: porous, of graphite, SEI, electrolyte" in printed
    assert (
        "graphite | SEI, in the electrode\n"
        "    SEI intercalation, electron transfer\n"
        "SEI | electrolyte, in the electrode\n"
        "    ion transfer, formation"
    ) in printed
    # an interface on which nothing happens is shown too
    at_rest = {ELECTRON_TRANSFER: net.ReactionLaws(kinetics=net.Equilibrium())}
    inner_only = net.Definition(
        COVERED, [SEI_INTERCALATION, ELECTRON_TRANSFER], constitutive(at_rest)
    )
    assert "SEI | electrolyte, in the electrode\n    no reaction" in str(inner_only)
    # a reaction within one phase needs no interface
    pairing = net.Reaction(
        "pairing", ELECTROLYTE[LI_ION] + ELECTROLYTE[ANION] >> ELECTROLYTE[SOLVENT]
    )
    assert defined(reactions=[*SEI_REACTIONS, pairing]).interfaces(pairing) == ()
