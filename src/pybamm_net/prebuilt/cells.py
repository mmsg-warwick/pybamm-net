"""Cells that are ready to solve: a model with its parameters.

Each is written with the blocks that any model is written with: regions,
species, phases, reactions, laws and a representation. They are examples of
how to do it as much as models to use, and their blocks are here to build
other models with.
"""

import pybamm

from ..builder import Model
from ..definition import (
    ButlerVolmer,
    Conduction,
    Constitutive,
    Defaults,
    Electroneutral,
    Equilibrium,
    Immobile,
    Incompressible,
    LatticeDiffusion,
    LatticeGas,
    OneWay,
    Phase,
    PhaseLaws,
    Reaction,
    ReactionLaws,
    RedlichKister,
    Region,
    SolvationMixture,
    Species,
    TwoCarrierTransport,
    VolumeConserving,
)
from ..parameters import lgm50_net, lgm50_net_sei
from ..representation import PorousStack

# Where things are
negative_particle = Region("negative particle")
positive_particle = Region("positive particle")
pores = Region("pores")
layer = Region("SEI")

# What there is
lattice = Species("lattice", charge=1)
Li = Species("Li")
e = Species("e-", charge=-1)
solvent = Species("solvent")
Li_ion = Species("Li+", charge=1)
anion = Species("anion", charge=-1)
product = Species("SEI product")

graphite = Phase("graphite", negative_particle, [lattice, Li, e])
nmc = Phase("NMC", positive_particle, [lattice, Li, e])
electrolyte = Phase("electrolyte", pores, [solvent, Li_ion, anion])
sei = Phase("SEI", layer, [product, Li_ion, e])

# What happens, without a layer
negative_intercalation = Reaction(
    "negative intercalation", graphite[Li] >> electrolyte[Li_ion] + graphite[e]
)
positive_intercalation = Reaction(
    "positive intercalation", nmc[Li] >> electrolyte[Li_ion] + nmc[e]
)

# and with one: intercalation at its inner face, the electrons that it takes
# from the particle, the ions that it gives to the electrolyte, and what makes
# it, written as the product dissolving
sei_intercalation = Reaction(
    "SEI intercalation", graphite[Li] >> sei[Li_ion] + graphite[e]
)
electron_transfer = Reaction("electron transfer", sei[e] >> graphite[e])
ion_transfer = Reaction("ion transfer", sei[Li_ion] >> electrolyte[Li_ion])
formation = Reaction(
    "formation", sei[product] >> electrolyte[Li_ion] + electrolyte[solvent] + sei[e]
)

LAYERS = ("negative electrode", "separator", "positive electrode")
DEFAULTS = Defaults(
    mechanics=Incompressible(),
    charge=Electroneutral(),
    kinetics=ButlerVolmer(),
    volume=VolumeConserving(),
)


def active_material(terms: int) -> PhaseLaws:
    """The laws of an active material: lithium on a lattice with a
    Redlich-Kister enthalpy of ``terms`` terms, which diffuses, and electrons
    that are conducted."""
    return PhaseLaws(
        mixing=RedlichKister(Li, lattice, terms=terms),
        transport=[LatticeDiffusion(Li), Conduction(e), Immobile(lattice)],
    )


#: The laws of the cell without a layer.
CELL_LAWS = {
    graphite: active_material(13),
    nmc: active_material(9),
    electrolyte: PhaseLaws(
        mixing=SolvationMixture(solvent, Li_ion, anion),
        transport=TwoCarrierTransport(Li_ion, anion, medium=solvent),
    ),
}
#: The laws that the layer adds: a mixed conductor on the lattice of its
#: product, with electron transfer at equilibrium and formation that does not
#: reverse.
SEI_LAWS = {
    sei: PhaseLaws(
        mixing=LatticeGas(Li_ion, product),
        transport=[TwoCarrierTransport(Li_ion, e), Immobile(product)],
    ),
    electron_transfer: ReactionLaws(kinetics=Equilibrium()),
    formation: ReactionLaws(kinetics=OneWay(ButlerVolmer(), "backward")),
}


def stack(**shells) -> PorousStack:
    """The representation of the two cells: two porous electrodes of spheres
    and a separator, with electrons at one potential within a particle."""
    return PorousStack(
        layers=LAYERS,
        pores=pores,
        spheres={
            negative_particle: "negative electrode",
            positive_particle: "positive electrode",
        },
        uniform_in_particle=[e],
        **shells,
    )


class FullCell(Model):
    """A lithium-ion cell without an SEI: two porous electrodes of spherical
    particles and a separator, filled with an electrolyte.

    * Graphite and NMC are lattices on which lithium has a Redlich-Kister
      free energy of mixing. Lithium diffuses in them along the gradient of
      its chemical potential, and electrons are conducted.
    * The electrolyte is an incompressible mixture in which each ion binds
      solvent, with the coupled transport of its two ions.
    * Lithium leaves each particle for the electrolyte by a Butler-Volmer
      reaction.

    Its default parameters are those of the set ``LGM50_NET``. It is driven by
    "Current function [A]" or by a ``pybamm.Experiment``.

    It is a :class:`~pybamm_net.Model` and nothing more: the class only gives
    it the phases, reactions, laws and representation of this module.
    """

    def __init__(self, name: str = "full cell"):
        super().__init__(
            phases=[graphite, nmc, electrolyte],
            reactions=[negative_intercalation, positive_intercalation],
            constitutive=Constitutive(CELL_LAWS, defaults=DEFAULTS),
            representation=stack(),
            terminals=(graphite[e], nmc[e]),
            name=name,
            default_parameter_values=pybamm.ParameterValues(
                lgm50_net.get_parameter_values()
            ),
        )


class FullCellWithSEI(Model):
    """The cell of :class:`FullCell` with a growing layer of SEI on its
    negative particles: the homogenised model of Manmi, Pohl, Landstorfer and
    Brosa Planella.

    The layer is a shell on each particle, a mixed conductor of lithium ions
    and electrons on the lattice of its product. Four reactions take the place
    of intercalation into graphite:

    * intercalation at the inner face, from the particle into the layer;
    * electron transfer at the inner face, at equilibrium;
    * ion transfer at the outer face, from the layer into the electrolyte;
    * formation at the outer face, which makes the product from an ion, a
      molecule of solvent and an electron, and does not reverse.

    The layer grows by the volume of the product that is made, and the pores
    lose the volume that it gains.

    Its default parameters are those of the set ``LGM50_NET_SEI``.
    """

    def __init__(self, name: str = "full cell with SEI"):
        super().__init__(
            phases=[graphite, nmc, electrolyte, sei],
            reactions=[
                sei_intercalation,
                electron_transfer,
                ion_transfer,
                formation,
                positive_intercalation,
            ],
            constitutive=Constitutive(CELL_LAWS | SEI_LAWS, defaults=DEFAULTS),
            representation=stack(shells={layer: negative_particle}),
            terminals=(graphite[e], nmc[e]),
            name=name,
            default_parameter_values=pybamm.ParameterValues(
                lgm50_net_sei.get_parameter_values()
            ),
        )
